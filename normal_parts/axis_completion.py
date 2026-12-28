"""Learn directed local appearance from repeated normal foregrounds."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .code_pixels import bins
from .landmark_support import field
from .repeated_material import RepeatedMaterial


def grid(center, axis, x, y):
    return np.float32(
        center + x[..., None] * axis + y[..., None] * (axis[::-1] * [-1, 1])
    )


@dataclass
class Pose:
    center: np.ndarray
    axis: np.ndarray
    spread: np.ndarray
    area: int

    def crop(self, im, r):
        y, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
        return cv.remap(im, grid(self.center, self.axis, x, y), None, cv.INTER_LINEAR)


def poses(mask, count):
    _, labels, stats, centers = cv.connectedComponentsWithStats(np.uint8(mask))
    for i in np.argsort(-stats[1:, 4])[:count] + 1:
        x, y, w, h, a = stats[i]
        if a < 4:
            continue
        coords = (
            np.column_stack(np.nonzero(labels[y : y + h, x : x + w] == i)[::-1])
            + [x, y]
            - centers[i]
        )
        vals, vecs = np.linalg.eigh(coords.T @ coords / a)
        u = vecs[:, 1]
        if (coords @ u > 0).sum() < a / 2:
            u = -u
        yield Pose(centers[i], u, np.sqrt(vals.clip(0)), int(a))


def intensity(im):
    return cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")


@dataclass
class Atlas:
    color: np.ndarray
    count: int
    r: int
    reference: np.ndarray
    size: np.ndarray
    start: int
    end: int

    def foreground(self, im):
        return im @ self.color > 0.45

    @classmethod
    def learn(cls, train, table, count):
        samples = [im[field(table, im) > 0.9] for im in train[:16]]
        pixels = np.concatenate(samples)
        if not len(pixels):
            return None
        v = np.median(pixels, axis=0)
        v -= v.mean()
        if np.linalg.norm(v) < 10:
            return None
        color = np.float32(v / (v @ v))
        observations = [
            (im, p)
            for im in train[:: max(1, len(train) // 48)]
            for p in poses(im @ color > 0.45, count)
        ]
        if not observations:
            return None
        size = np.median([p.spread for _, p in observations], axis=0)
        r = round(size[1] * 2.4)
        if r < 12 or 5 * round(size[0]) + 2 >= r or size[1] < size[0] * 1.5:
            return None
        reference = np.median(
            np.stack([p.crop(im, r) for im, p in observations]), axis=0
        ).astype("f")
        center = intensity(reference)[r, 2 * r :]
        bright = center - center.min()
        body = np.flatnonzero(reference[r, 2 * r :] @ color > 0.45)
        occupied = np.flatnonzero(bright > bright.max() * 0.15)
        if not len(body) or not len(occupied) or occupied[-1] - body[-1] < r / 2:
            return None
        return cls(
            color, count, r, reference, size, int(body[-1] + 1), int(occupied[-1] + 1)
        )

    def candidates(self, im):
        return list(poses(self.foreground(im), self.count))

    def recover(self, im, p):
        """Fit visible evidence to one end of the normal appearance."""
        r = self.r
        y, x = np.mgrid[-r : r + 1, -r : r + 1]
        color = np.clip(im @ self.color, 0, 1).astype("f")
        gray = intensity(im)
        ref = self.reference
        core = np.clip(ref @ self.color, 0, 1)
        loc = np.rint(p.center).astype(int)
        yy, xx = np.mgrid[-2 * r : 2 * r + 1, -2 * r : 2 * r + 1]
        crop = cv.remap(
            color, np.float32(loc + np.stack([xx, yy], -1)), None, cv.INTER_LINEAR
        )
        _, labels, _, centers = cv.connectedComponentsWithStats(np.uint8(crop > 0.45))
        if len(centers) < 2:
            return p
        chosen = np.linalg.norm(centers[1:] - 2 * r, axis=1).argmin() + 1
        crop *= cv.dilate(np.uint8(labels == chosen), np.ones((3, 3), "uint8"))
        # Seek a surviving elongated response on either side of the fragment.
        a = np.arange(360) * np.pi / 180
        u = np.column_stack([np.cos(a), np.sin(a)])
        steps = np.arange(round(self.size[0]), self.end)
        rays = p.center + u[:, None] * steps[None, :, None]
        wing = u[:, ::-1] * [-1, 1] * self.size[0]
        samples = [
            cv.remap(gray, np.float32(rays + t * wing[:, None]), None, cv.INTER_LINEAR)
            for t in [-1, 0, 1]
        ]
        response = (samples[1] - np.maximum(samples[0], samples[2])).clip(0, 100)
        width = (self.end - self.start) * 2 // 3
        strength = cv.blur(response, (width, 1))[:, width // 2 : -width // 2].max(1)
        # A small fragment may consist mostly of the transverse end.
        compact = p.spread[1] < 0.6 * self.size[1]
        axis = p.axis[::-1] * [-1, 1] if compact else p.axis
        strength[abs(u @ axis) < 0.95] = 0
        direction = u[strength.argmax()]
        confident = strength.max() > 40
        best = -np.inf
        for angle in np.arange(0, 360, 5):
            u = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
            if abs(u @ axis) < 0.95 or (
                confident and not compact and u @ direction < 0.98
            ):
                continue
            idx = grid([2 * r, r], u * [1, -1], x, y)
            mask = cv.remap(core, idx, None, cv.INTER_LINEAR)

            score = cv.matchTemplate(crop, mask, cv.TM_CCORR)
            _, peak, _, pos = cv.minMaxLoc(score)
            # The remaining transverse end must align with the bulk
            # of the fragment, even if a nearby line is stronger.
            if compact and (pos - np.array([r, r])) @ u > -0.6 * self.size[1]:
                continue
            if peak > best:
                best = peak
                pose = Pose(loc + pos - np.array([r, r]), u, p.spread, p.area)
        if not np.isfinite(best):
            return p
        if not confident and pose.spread[1] > 0.6 * self.size[1]:
            pose.axis = -pose.axis
            pose.center = pose.center + pose.axis * (
                2 * r - np.nonzero(core[r] > 0.45)[0][0] - self.start
            )
        return pose

    def missing(self, im, p):
        r = self.r
        y, x = np.mgrid[: im.shape[0], : im.shape[1]]
        target = grid([2 * r, r], p.axis * [1, -1], x - p.center[0], y - p.center[1])
        ref = cv.remap(self.reference, target, None, cv.INTER_LINEAR)
        expected = ref @ self.color > 0.35
        observed = im @ self.color > 0.45
        missing = expected & ~observed
        _, l, stats, _ = cv.connectedComponentsWithStats(np.uint8(missing))
        body = (l > 0) & (stats[l, 4] > self.size[0] ** 2)
        extension = (
            (target[..., 0] >= 2 * r + self.start)
            & (target[..., 0] < 2 * r + self.end)
            & (abs(target[..., 1] - r) < 2)
        )
        if (
            extension.any()
            and np.mean(intensity(im)[extension]) < 60
            and np.percentile(intensity(im)[extension], 90) < 100
        ):
            body |= extension
        return (
            cv.dilate(np.uint8(body), cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)))
            > 0
        )


def traces(atlas, view):
    """Compare straight continuations at small angles to their flanks."""
    r = atlas.r
    lateral = round(atlas.size[0])
    x = np.arange(atlas.start + 2, atlas.end - 2)
    offsets = np.linspace(-lateral - 1, lateral + 1, 25)
    y = offsets[:, None] * (x - atlas.start / 2) / (atlas.end - atlas.start / 2)
    xy = np.float32(np.stack((2 * r + np.broadcast_to(x, y.shape), r + y), -1))
    gray = intensity(view)
    lo, mid, hi = [
        cv.remap(gray, xy + np.float32([0, t]), None, cv.INTER_LINEAR)
        for t in (-lateral, 0, lateral)
    ]
    contrast = mid - np.maximum(lo, hi)
    score = (mid - 30).clip(0, 40) + 0.5 * contrast.clip(0, 60)
    weakest = np.sort(score, 1)[:, : max(1, len(x) // 3)].mean(1)
    line = (mid.clip(0, 180) + contrast.clip(-30, 100)).mean(1).argmax()
    return float(weakest.max()), float(offsets[line]), xy[line]


def features(atlas, view, p, shape):
    r = atlas.r
    # Restrict the regressor to the core. The extended line supplies
    # training targets but is never part of the network input.
    core = view[:, 2 * r - atlas.start : 2 * r + atlas.start] @ atlas.color
    values = np.clip(core, 0, 1)
    center = (values * np.arange(-r, r + 1)[:, None]).sum(0) / values.sum(0).clip(1)
    return np.float32(
        np.r_[
            center / atlas.size[0],
            values.sum(0) / r,
            p.axis,
            p.center / shape[1::-1],
            p.spread / atlas.size,
        ]
    )


def train_direction(atlas, train, seed):
    data = []
    positive = np.zeros(32768)
    negative = np.zeros(32768)
    for im in train:
        for p in atlas.candidates(im):
            view = p.crop(im, atlas.r)
            score, offset, xy = traces(atlas, view)
            if score < 35:
                continue
            data.append((features(atlas, view, p, im.shape), offset))
            x, y = np.rint(xy).astype(int).T
            codes = bins(view)
            np.add.at(positive, codes[y, x], 1)
            for d in (-4, -3, -2, -1, 1, 2, 3, 4):
                np.add.at(negative, codes[y + d * round(atlas.size[0]), x], 1)
    if len(data) < 64:
        return None
    x, y = zip(*data, strict=True)
    inputs = torch.from_numpy(np.stack(x))
    targets = torch.FloatTensor(y)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(inputs.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(500):
            indices = torch.randint(len(inputs), (128,))
            pred = net(inputs[indices]).flatten()
            loss = nn.functional.smooth_l1_loss(pred, targets[indices])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), positive > negative + 1


@dataclass
class Completion:
    atlas: Atlas
    net: nn.Module
    colors: np.ndarray
    short: float
    weak: float

    @classmethod
    def learn(cls, train, val, material, seed):
        atlas = Atlas.learn(
            train, material.table, len(material.mass.assignments["learned"].typical)
        )
        return cls.from_atlas(train, val, atlas, seed)

    @classmethod
    def from_atlas(cls, train, val, atlas, seed):
        if atlas is None:
            return None
        fit = train_direction(atlas, train, seed)
        if fit is None:
            return None
        model = cls(atlas, *fit, 0, 0)
        samples = [model.observe(im) for im in val]
        if not any(samples):
            return None
        model.short = min(row[0] for rows in samples for row in rows)
        model.weak = min(row[1] for rows in samples for row in rows)
        return model

    def observe(self, im):
        rows = []
        for p in self.atlas.candidates(im):
            view = p.crop(im, self.atlas.r)
            score = max(traces(self.atlas, z)[0] for z in (view, view[:, ::-1]))
            rows.append((float(p.spread[1]), score, p, view))
        return rows

    @torch.no_grad()
    def extension(self, im, p, view, neural):
        atlas = self.atlas
        r = atlas.r
        offset = (
            self.net(torch.from_numpy(features(atlas, view, p, im.shape))).item()
            if neural
            else 0
        )
        y, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
        dy = offset * (x - atlas.start / 2) / (atlas.end - atlas.start / 2)
        strip = (x >= atlas.start) & (x < atlas.end)
        expected = strip & (np.abs(y - dy) <= 1.95)
        seen = self.colors[bins(view)] & strip
        pieces = cv.morphologyEx(
            np.uint8(seen), cv.MORPH_CLOSE, np.ones((3, 3), "uint8")
        )
        _, labels = cv.connectedComponents(pieces)
        ids = np.unique(labels[expected & (x < atlas.start + atlas.size[0])])
        actual = np.isin(labels, ids[ids > 0])
        displaced = actual & (abs(y - dy) > 2.5)
        if displaced.sum() > atlas.size[0] * 2:
            local = (
                cv.dilate(
                    np.uint8(actual), cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
                )
                > 0
            )
            active = (abs(y - dy) > 2.5) & actual
            start = max(atlas.start, np.percentile(x[active], 5) - atlas.size[0])
            result = (local | expected) & (x >= start)
        else:
            stop = np.percentile(x[actual], 98) if actual.any() else atlas.start
            result = expected & (x >= stop)
        yy, xx = np.mgrid[: im.shape[0], : im.shape[1]]
        target = grid([2 * r, r], p.axis * [1, -1], xx - p.center[0], yy - p.center[1])
        return cv.remap(np.uint8(result), target, None, cv.INTER_NEAREST) > 0

    def masks(self, im):
        rows = self.observe(im)
        empty = np.zeros(im.shape[:2], bool)
        if not rows:
            return empty, empty, empty
        length, _, p, _ = min(rows, key=lambda a: a[0])
        if length < self.short:
            mask = self.atlas.missing(im, self.atlas.recover(im, p))
            return mask, mask, mask
        _, score, p, view = min(rows, key=lambda a: a[1])
        if score < self.weak * 0.75:
            return (
                empty,
                self.extension(im, p, view, False),
                self.extension(im, p, view, True),
            )
        return empty, empty, empty


@dataclass
class AxisCompletion:
    prior: RepeatedMaterial
    model: Completion | None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = RepeatedMaterial.learn(train, val, seed)
        return cls(
            prior,
            Completion.learn(train, val, prior.material, seed)
            if prior.material
            else None,
        )

    def masks(self, im):
        old = self.prior.predict(im)
        body, straight, neural = (
            (old, old, old) if old.any() or self.model is None else self.model.masks(im)
        )
        return {"prior": old, "body": body, "straight": straight, "neural": neural}

    def predict(self, im):
        return self.masks(im)["neural"]
