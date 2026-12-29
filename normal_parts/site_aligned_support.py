"""Learn which local appearances belong on each aligned support."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends


def warp(image, matrix, shape):
    return cv.warpAffine(
        image, matrix, shape[::-1], flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
    )


def crops(image, bridge, margin):
    boxes = ends(image, bridge.cut, bridge.response)
    if len(boxes) != 2:
        return []
    out = []
    for side, (x, y, w, h) in enumerate(boxes):
        label = int(np.argmin(abs(bridge.heights - h)))
        height = int(bridge.heights[label])
        sign = 1 if side else -1
        edge = x if side else x + w - 1
        matrix = np.float32(
            [[sign, 0, edge - sign * margin], [0, 1, y + (h - height) / 2 - margin]]
        )
        shape = (height + 2 * margin, bridge.depth + 2 * margin)
        out.append((label, warp(image, matrix, shape), matrix))
    return out


def contrast(crop, channels):
    high, low = channels
    a = crop.astype("f")
    return (a[:, :, high] - a[:, :, low] + 0.5 * a.mean(2)) / 255


def register(crop, ref, channels):
    try:
        _, m = cv.findTransformECC(
            ref,
            contrast(crop, channels),
            np.eye(2, 3, dtype="f"),
            cv.MOTION_EUCLIDEAN,
            (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 25, 0.0001),
            None,
            5,
        )
    except cv.error:
        return None
    if (
        not np.isfinite(m).all()
        or abs(m[0, 1]) > 0.35
        or abs(m[:, 2]).max() > max(crop.shape) * 0.35
    ):
        return None
    return warp(crop, m, ref.shape), m


def displacement(crop, ref, channels, margin):
    """Check for a damaged edge biasing the initial position."""
    padded = cv.copyMakeBorder(
        contrast(crop, channels), 0, 0, margin, margin, cv.BORDER_REPLICATE
    )
    costs = []
    for dx in range(-margin, margin + 1):
        a = padded[:, margin + dx : margin + dx + crop.shape[1]]
        costs.append(
            np.minimum(abs(a - ref), 0.25)[margin:-margin, margin:-margin].mean()
        )
    return int(np.argmin(costs) - margin)


@dataclass
class Registration:
    channels: tuple
    margin: int
    references: dict

    @classmethod
    def learn(cls, train, bridge):
        margin = max(1, round(bridge.pitch / 2))
        tiles = [
            item for im in train for item in crops(bridge.orient(im), bridge, margin)
        ]
        if not tiles:
            return None
        color = np.mean([c.mean((0, 1)) for _, c, _ in tiles], 0)
        channels = (color.argmax(), color.argmin())
        refs = {}
        for label in range(len(bridge.heights)):
            items = [c for j, c, _ in tiles if j == label][:50]
            if not items:
                continue
            mean = np.mean([contrast(c, channels) for c in items], 0)
            aligned = [
                a[0] for c in items if (a := register(c, mean, channels)) is not None
            ]
            if aligned:
                refs[label] = np.mean([contrast(c, channels) for c in aligned], 0)
        return cls(channels, margin, refs) if refs else None

    def aligned(self, image, bridge):
        for label, crop, matrix in crops(image, bridge, self.margin):
            if label not in self.references:
                continue
            ref = self.references[label]
            result = register(crop, ref, self.channels)
            if result is None:
                continue
            tile, m = result
            transform = matrix @ np.vstack([m, [0, 0, 1]])
            shift = displacement(tile, ref, self.channels, self.margin)
            if abs(shift) > 1:
                transform[:, 2] += transform[:, 0] * shift
                tile = warp(image, transform, ref.shape)
            yield label, tile, transform


def describe(tile):
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY).astype("f")
    x = np.dstack((tile, np.ptp(tile, axis=2), abs(gray - cv.blur(gray, (5, 5)))))
    return np.concatenate([cv.blur(x, (n, n)) for n in (3, 9)], 2)


def features(x, mean, std):
    return torch.cat((x / 128 - 1, mean / 128 - 1, std / 40, (x - mean) / std), -1)


def fit(tiles, seed):
    """Contrast matched locations with random reassignments of healthy patches."""
    stats = {}
    rng = np.random.default_rng(seed)
    groups = []
    for label in sorted(tiles):
        items = np.stack([describe(c) for c in tiles[label]])
        mean = items.mean(0)
        std = items.std(0).clip(4)
        stats[label] = mean, std
        selected = items.reshape(len(items), -1, 10)
        y = rng.integers(len(items), size=80000)
        x = rng.integers(selected.shape[1], size=len(y))
        groups.append(
            np.hstack((selected[y, x], mean.reshape(-1, 10)[x], std.reshape(-1, 10)[x]))
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = torch.from_numpy(np.vstack(groups))
        net = nn.Sequential(
            nn.Linear(40, 40), nn.SiLU(), nn.Linear(40, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(600):
            x, m, v = data[torch.randint(len(data), (512,))].chunk(3, dim=1)
            good = features(x, m, v)
            bad = features(x[torch.randperm(len(x))], m, v)
            p, q = net(torch.cat([good, bad])).chunk(2)
            loss = nn.functional.softplus(p).mean() + nn.functional.softplus(-q).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), stats


def components(field, floor):
    excess = (field - floor).clip(0)
    _, labels = cv.connectedComponents((excess > 0).astype("B"))
    return np.bincount(labels.ravel(), excess.ravel()), labels


@dataclass
class AlignedSupport:
    registration: Registration
    net: nn.Module
    stats: dict
    floor: float = 0.0
    limit: float = 0.0

    @classmethod
    def learn(cls, bridge, train, validation, seed):
        reg = Registration.learn(train, bridge)
        if reg is None:
            return None
        rows = [
            list(reg.aligned(bridge.orient(im), bridge))
            for batch in (train, validation)
            for im in batch
        ]
        groups = {}
        for row in rows[: len(train)]:
            for label, tile, _ in row:
                groups.setdefault(label, []).append(tile)
        if not groups:
            return None
        model = cls(reg, *fit(groups, seed))
        fields = [[model.score(j, c) for j, c, _ in row if j in groups] for row in rows]
        peaks = [max((z.max() for z in row), default=0.0) for row in fields]
        model.floor = np.percentile(peaks, 95)
        model.limit = 2.5 * max(
            components(z, model.floor)[0].max() for row in fields for z in row
        )
        return model

    @torch.no_grad()
    def score(self, label, tile):
        x = features(*map(torch.from_numpy, [describe(tile), *self.stats[label]]))
        f = cv.blur(self.net(x)[:, :, 0].numpy(), (7, 7))
        r = self.registration.margin
        f[:r] = 0
        f[-r:] = 0
        f[:, :r] = 0
        f[:, -r:] = 0
        return f

    def predict(self, bridge, image, prior):
        if prior.any():
            return prior
        im = bridge.orient(image)
        out = np.zeros(im.shape[:2], bool)
        for label, tile, matrix in self.registration.aligned(im, bridge):
            if label not in self.stats:
                continue
            weights, labels = components(self.score(label, tile), self.floor)
            keep = weights[labels] > self.limit
            if keep.any():
                out |= (
                    cv.warpAffine(
                        keep.astype("B"),
                        matrix,
                        out.shape[::-1],
                        flags=cv.INTER_NEAREST,
                    )
                    > 0
                )
        return out.T if bridge.axis else out
