"""Find repeated, independently moving patches and learn their inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def proposals(im, r):
    a = im.astype("f")
    diff = cv.GaussianBlur(a, (0, 0), r * 0.2) - cv.GaussianBlur(a, (0, 0), r * 0.8)
    for sign in [1, -1]:
        b = diff * sign
        y, x = np.where((b == cv.dilate(b, np.ones((r + 1, r + 1), "B"))) & (b > 8))
        for j in np.argsort(-b[y, x])[:5]:
            u, v = y[j], x[j]
            z = a[u - r : u + r + 1, v - r : v + r + 1]
            if z.shape == (2 * r + 1, 2 * r + 1):
                yield np.mean([np.rot90(z, i) for i in range(4)], 0).astype("B")


def peaks(im, t):
    r = len(t) // 2
    m = cv.matchTemplate(im, t, cv.TM_CCOEFF_NORMED)
    y, x = np.where((m == cv.dilate(m, np.ones(t.shape, "B"))) & (m > 0))
    j = np.argsort(-m[y, x])[:11]
    return np.stack([x[j] + r, y[j] + r, m[y[j], x[j]]], 1)


def spacing(xy, r):
    drift = np.median(
        np.linalg.norm(xy[1:, :, None] - xy[:-1, None, :], axis=-1).min(-1)
    )
    # Sort pair distances so changing peak order cannot mimic changing spacing.
    i, j = np.triu_indices(xy.shape[1], 1)
    gaps = np.linalg.norm(xy[:, i] - xy[:, j], axis=-1)
    return drift > r and np.median(np.std(np.sort(gaps, 1), axis=0)) > r * 0.4


def choices(images, t):
    r = len(t) // 2
    rows = [peaks(a, t) for a in images]
    n = min(map(len, rows))
    if n < 3:
        return
    p = np.stack([a[:n] for a in rows])
    for k in range(2, n):
        lo = np.quantile(p[:, k - 1, 2], 0.2)
        hi = np.quantile(p[:, k, 2], 0.8)
        if lo > hi and spacing(p[:, :k, :2], r):
            yield lo - hi, k, t, p[:, :k]


def crops(images, p, r):
    return np.stack(
        [
            [
                im[y - r : y + r + 1, x - r : x + r + 1]
                for x, y in row[:, :2].astype(int)
            ]
            for im, row in zip(images, p, strict=True)
        ]
    )


def discover(images):
    if len(images) < 40:
        return None
    options = (
        option
        for r in (6, 9, 13, 19, 28, 40)
        if 2 * r + 1 <= min(images[0].shape)
        for im in images[:2]
        for t in proposals(im, r)
        for option in choices(images[2:14], t)
    )
    best = max(options, key=lambda a: a[0], default=None)
    if best is None:
        return None
    _, count, t, pts = best
    template = crops(images[2:14], pts, len(t) // 2).mean((0, 1)).astype("B")
    if any(n == count for _, n, _, _ in choices(images[14:40], template)):
        return template, count
    return None


def prepare(a):
    z = np.stack(
        [
            cv.resize(t, (9, 9), interpolation=cv.INTER_AREA)
            for t in a.reshape(-1, *a.shape[-2:])
        ]
    )
    values = np.mean([np.rot90(z, j, (1, 2)) for j in range(4)], 0)
    return torch.tensor(values.reshape(*a.shape[:2], -1), dtype=torch.float32) / 128 - 1


@torch.random.fork_rng(devices=[])
def train(x, count, seed, steps=250, shuffle=False):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.size(-1), 32), nn.SiLU(), nn.Linear(32, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    if shuffle:
        x = x.clone()
        order = torch.randperm(
            len(x) * count, generator=torch.Generator().manual_seed(seed)
        )
        x[:, :count] = x[:, :count].flatten(0, 1)[order].reshape_as(x[:, :count])
    for _ in range(steps):
        a = x[torch.randint(len(x), (64,))]
        raw = net(a)
        labels = (torch.arange(x.size(1)) < count).float().expand(len(a), -1)
        loss = nn.functional.binary_cross_entropy_with_logits(raw[..., 0], labels)
        p = raw[:, :count, 1].sigmoid()
        # Prefer differences between items with little variation in the sum.
        loss = loss + p.sum(1).var() / (p.var() + 0.0001) - p.var() * 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def split(logits, count):
    totals = (logits[:, :count, 1] > 0).sum(1)
    expected = int(totals.mode().values)
    if 0 < expected < count and (totals == expected).float().mean() >= 0.95:
        return expected
    return None


@dataclass
class Search:
    template: np.ndarray
    count: int

    def observe(self, images):
        rows = [peaks(a, self.template) for a in images]
        n = min(self.count * 2, 11)
        r = len(self.template) // 2
        p = np.tile([float(r), float(r), -1.0], (len(rows), n, 1))
        for target, row in zip(p, rows, strict=True):
            target[: len(row[:n])] = row[:n]
        return p, prepare(crops(images, p, len(self.template) // 2))

    def area(self, shape, p):
        centers = p[:, : self.count, :2].reshape(-1, 2).astype("i")
        result = np.zeros(shape, "B")
        cv.fillConvexPoly(result, cv.convexHull(centers), 1)
        return cv.dilate(result, np.ones(self.template.shape, "B")) > 0

    def outline(self, area, row, active, types, expected):
        n = int(active.sum())
        if n < self.count or (
            n == self.count
            and expected is not None
            and int(types[active].sum()) != expected
        ):
            return area
        out = np.zeros(area.shape, "B")
        if n > self.count:
            selected = active.copy()
            if expected is not None:
                for label, total in [(True, expected), (False, self.count - expected)]:
                    if (active & (types == label)).sum() <= total:
                        selected[types == label] = False
            for point in row[selected, :2].astype(int):
                cv.circle(out, tuple(point), len(self.template) // 2, 1, -1)
        return out > 0


@dataclass
class Space:
    mean: np.ndarray
    region: np.ndarray
    cutoff: float
    radius: int

    @classmethod
    def learn(cls, search, images, p):
        from .motif_space import bounds

        mean = np.mean(images, axis=0).astype("f")
        pts = p[:, : search.count, :2].reshape(-1, 2)
        x0, x1 = bounds(mean.mean(0), pts[:, 0])
        y0, y1 = bounds(mean.mean(1), pts[:, 1])
        region = np.zeros(mean.shape, bool)
        region[y0:y1, x0:x1] = True
        hull = search.area(mean.shape, p)
        bright = np.stack([cv.subtract(im, mean.astype("B"))[hull] for im in images])
        cutoff = cv.threshold(bright, 0, 1, cv.THRESH_OTSU)[0]
        return cls(mean, region, cutoff, len(search.template) // 2)

    def available(self, image, points):
        bright = (np.maximum(image - self.mean, 0).astype("B") > self.cutoff).astype(
            "B"
        )
        k = 2 * (self.radius // 5) + 1
        occupied = cv.morphologyEx(bright, cv.MORPH_CLOSE, np.ones((k, k), "B"))
        for point in points[:, :2].astype(int):
            cv.circle(occupied, tuple(point), round(0.75 * self.radius), 1, -1)
        return self.region & ~occupied.astype(bool)
