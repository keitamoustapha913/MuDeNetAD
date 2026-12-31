"""Learn which interior sites carry a trace from healthy exterior paths."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .attachment_trace import Trace
from .paired_links import support_bounds, thumbnail


def sides(image, width):
    bounds = support_bounds(image, thumbnail(image))
    if bounds is None:
        return None
    result = []
    for j, (edge, top, bottom) in enumerate(bounds):
        center = (top + bottom) / 2
        depth = 8 * width
        side = image[:, ::-1] if j else image
        x = image.shape[1] - 1 - edge if j else edge
        if x < depth or bottom - top < 2 * width:
            return None
        patch = cv.getRectSubPix(
            np.ascontiguousarray(side),
            (depth, 20 * width + 1),
            (x - (depth + 1) / 2, center),
        )
        result.append((patch, bottom - top, center, x))
    return result


def spacing(samples, width):
    scores = []
    for patch, h, _, _ in samples[::6]:
        if h < 8 * width or h > len(patch):
            continue
        d = int(h * 0.45)
        mid = len(patch) // 2
        gray = cv.cvtColor(patch[mid - d : mid + d], cv.COLOR_BGR2GRAY).astype("f")
        scores.append(
            [abs(gray[p:] - gray[:-p]).mean() for p in range(2 * width, 5 * width)]
        )
    if not scores:
        return None
    score = np.mean(scores, 0)
    k = int(score.argmin())
    return k + 2 * width if 0 < k < len(score) - 1 else None


def sites(side, pitch):
    patch, h, _, _ = side
    n = round(h / pitch)
    rows = (np.arange(n) - (n - 1) / 2) * pitch
    if n < 2 or n * pitch > len(patch):
        return None
    return rows, np.stack(
        [
            cv.getRectSubPix(
                patch,
                (patch.shape[1], pitch),
                ((patch.shape[1] - 1) / 2, len(patch) // 2 + r),
            )
            for r in rows
        ]
    )


def examples(images, labels, width):
    samples = []
    for im, (x, y, _) in zip(images, labels, strict=True):
        pair = sides(im, width)
        if pair is None:
            return None
        color = np.median(im[np.rint(y).astype(int).clip(0, len(im) - 1), x], 0)
        for side, endpoint in zip(pair, (y[0], y[-1]), strict=True):
            samples.append((side, endpoint - side[2], color))
    return samples


def training(samples, pitch):
    groups = []
    for side, y, color in samples:
        result = sites(side, pitch)
        if result is None:
            return None
        rows, patches = result
        groups.append((patches, int(abs(rows - y).argmin()), color))
    return groups


def footprint(groups):
    colors = np.array([c for _, _, c in groups])
    colors -= colors.mean(0)
    score = np.mean(
        [
            (
                (patches[i].astype("f") - np.delete(patches, i, axis=0).mean(0)) * color
            ).sum(2)
            for (patches, i, _), color in zip(groups, colors, strict=True)
        ],
        0,
    )
    if score.max() <= 0:
        return None
    binary = cv.threshold(
        np.uint8(255 * score.clip(0) / score.max()), 0, 1, cv.THRESH_OTSU
    )[1]
    _, _, stats, _ = cv.connectedComponentsWithStats(binary)
    return tuple(map(int, max(stats[1:], key=lambda s: s[4])[:4]))


def features(patches, *, normalize=True):
    a = np.stack(
        [cv.resize(p, (20, 8), interpolation=cv.INTER_AREA) for p in patches]
    ).astype("f")
    if not normalize:
        return torch.tensor(a).flatten(1) / 127.5 - 1
    return torch.tensor(
        (a - a.mean((1, 2), keepdims=True)) / a.std((1, 2), keepdims=True).clip(8)
    ).flatten(1)


@torch.random.fork_rng(devices=[])
def learn(groups, seed, *, normalize=True):
    torch.manual_seed(seed)
    x = features(np.concatenate([p for p, _, _ in groups]), normalize=normalize)
    y = torch.tensor(
        np.concatenate([np.arange(len(p)) == i for p, i, _ in groups]),
        dtype=torch.float32,
    )
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(500):
        idx = torch.randint(len(y), (64,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx])[:, 0], y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def logits(net, patches):
    x = features(patches)
    return torch.stack([model(x)[:, 0] for model in net]).amax(0).numpy()


def missing(pair, limit):
    if len(pair[0]) != len(pair[1]):
        return None
    for j in (0, 1):
        partner = pair[1 - j]
        if pair[j].max() < min(limit, 0) and (partner > 0).sum() == 1:
            return j, int(partner.argmax())
    return None


@dataclass
class Attachment:
    turns: int
    width: int
    pitch: int
    window: tuple
    net: tuple[nn.Module, ...]
    limit: float
    color: nn.Module
    trace: Trace | None = None

    @torch.no_grad()
    def scores(self, patches):
        # A positive raw-color prediction vetoes absence but cannot nominate a partner.
        values = logits(self.net, patches)
        occupied = self.color(features(patches, normalize=False))[:, 0].numpy() > 0
        return np.where(occupied, values.clip(0), values)

    @classmethod
    def fit(cls, data, seed):
        if data is None:
            return None
        turns, images, _, labels = data
        width = round(float(np.median([p[2] for p in labels["train"]])))
        if width < 2:
            return None
        train, valid = [
            examples(images[k], labels[k], width) for k in ("train", "validation")
        ]
        if not train or not valid:
            return None
        pitch = spacing([s for s, _, _ in train], width)
        if pitch is None:
            return None
        groups, checks = training(train, pitch), training(valid, pitch)
        if not groups or not checks:
            return None
        for group in (groups, checks):
            if (
                np.mean(
                    [
                        len(a) == len(b) and i == j
                        for (a, i, _), (b, j, _) in zip(
                            group[::2], group[1::2], strict=True
                        )
                    ]
                )
                < 0.95
            ):
                return None
        window = footprint(groups)
        if window is None:
            return None
        net = tuple(learn(groups, seed + i) for i in range(3))
        limit = min(
            float(logits((model,), p).max())
            for model in net
            for p, _, _ in groups + checks
        )
        return cls(
            turns,
            width,
            pitch,
            window,
            net,
            limit,
            learn(groups, seed, normalize=False),
            Trace.fit(data, train, groups, pitch, width),
        )

    def propose(self, image):
        view = np.rot90(image, self.turns)
        pair = sides(view, self.width)
        if pair is None:
            return None
        crops = [sites(side, self.pitch) for side in pair]
        if any(c is None for c in crops):
            return None
        prediction = missing([self.scores(c[1]) for c in crops], self.limit)
        if prediction is None:
            return None
        j, i = prediction
        patch, _, center, edge = pair[j]
        x, y, w, h = self.window
        left = round(edge - patch.shape[1] + x)
        top = round(center + crops[j][0][i] - (self.pitch - 1) / 2 + y)
        mask = np.zeros(view.shape[:2], bool)
        side = mask[:, ::-1] if j else mask
        side[max(0, top) : max(0, top + h), left : left + w] = True
        if self.trace is not None:
            self.trace.extend(view, side, j, edge, center + crops[j][0][i], self.width)
        return np.rot90(mask, -self.turns)

    def fill(self, image, prior):
        if prior.any():
            return prior
        proposal = self.propose(image)
        return prior if proposal is None else proposal
