"""Learn whether the thin material between two thicker parts predicts their size."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def parts(x, cut, k):
    closed = cv.morphologyEx(
        (x > cut).astype("B"), cv.MORPH_CLOSE, np.ones((5, 5), "B")
    )
    mask = cv.morphologyEx(closed, cv.MORPH_OPEN, np.ones((k, k), "B"))
    _, labels, stats, centers = cv.connectedComponentsWithStats(mask)
    sizes = stats[1:, 4]
    ids = np.flatnonzero(sizes >= max(10, 0.15 * sizes.max(initial=0))) + 1
    return labels, ids, centers[ids], stats[ids, 4]


def paired(x, cut, k):
    _, ids, _, sizes = parts(x, cut, k)
    return len(ids) == 2 and sizes.min() > 0.65 * sizes.max()


def discover(train, valid):
    cut = cv.threshold(np.stack(train).reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    scores = []
    for k in (1, 5, 9, 13, 17, 21, 25):
        a = sum(paired(x, cut, k) for x in train)
        b = sum(paired(x, cut, k) for x in valid)
        scores.append((k, int(a), int(b)))
    return (
        cut,
        scores,
        next((k for k, a, b in scores if a == len(train) and b == len(valid)), None),
    )


@dataclass
class Pair:
    span: float
    widths: np.ndarray
    color: np.ndarray
    density: float
    offset: float
    along: np.ndarray
    across: np.ndarray
    path: np.ndarray
    depth: float


def measure(im, x, cut, k):
    labels, ids, centers, _ = parts(x, cut, k)
    if len(ids) != 2:
        return len(ids)
    delta = centers[1] - centers[0]
    span = np.linalg.norm(delta)
    if span < 1:
        return 1
    u, v = delta / span
    y, z = np.indices(x.shape)
    z = z - centers[:, 0].mean()
    y = y - centers[:, 1].mean()
    along = u * z + v * y
    across = u * y - v * z
    widths = np.array(
        [np.ptp(np.percentile(across[labels == i], [1, 99])) + 1 for i in ids]
    )
    depth = np.mean(
        [np.ptp(np.percentile(along[labels == i], [1, 99])) + 1 for i in ids]
    )
    gap = max(1, span - 1.4 * depth)
    path = (abs(along) < gap / 2) & (x > cut * 0.65)
    pixels = cv.resize(im, x.shape[::-1], interpolation=cv.INTER_AREA)[path]
    color = pixels.mean(0) / 255 if len(pixels) else np.zeros(3)
    sides = [across[path & (along * s > gap * 0.25)] for s in (-1, 1)]
    offset = (
        abs(np.median(sides[0]) - np.median(sides[1])) if all(map(len, sides)) else 0
    )
    return Pair(
        span, widths, color, path.sum() / gap, offset, along, across, path, depth
    )


@torch.random.fork_rng(devices=[])
def learn(train, seed, shuffle=False):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack([p.color for p in train]), dtype=torch.float32)
    y = torch.tensor([p.widths.mean() for p in train], dtype=torch.float32)
    scale = y.mean()
    net = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
    if shuffle:
        y = y[torch.randperm(len(y))]
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(400):
        loss = (net(x).flatten() - y / scale).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def predict(p):
        with torch.no_grad():
            return float(
                scale * net(torch.tensor(p.color, dtype=torch.float32)).squeeze()
            )

    return predict


class Inspector:
    def __init__(self, healthy, predict=None):
        self.predict = predict
        self.minimum = 0.85 * min(p.span for p in healthy)
        self.density = np.array(
            [
                0.7 * min(p.density for p in healthy),
                1.25 * max(p.density for p in healthy),
            ]
        )
        self.offset = 1.1 * max(p.offset for p in healthy)
        if predict:
            self.error = 1.5 * max(max(abs(p.widths - predict(p))) for p in healthy)

    def mask(self, p, shape):
        if isinstance(p, int):
            return np.full(shape, p == 0)
        if p.span < self.minimum:
            return np.ones(shape, bool)
        inside = abs(p.along) < (p.span - p.depth) / 2
        if p.density < self.density[0]:
            return inside & (abs(p.across) < p.widths.mean() / 2)
        if p.density > self.density[1]:
            return p.path
        if self.predict:
            expected = self.predict(p)
            if max(abs(p.widths - expected)) > self.error:
                observed = np.where(p.along < 0, p.widths[0], p.widths[1])
                ends = abs(abs(p.along) - p.span / 2) < p.depth * 0.75
                return p.path | (
                    ends
                    & ((abs(p.across) < expected / 2) ^ (abs(p.across) < observed / 2))
                )
        if p.offset > self.offset:
            lo, hi = np.percentile(p.across[p.path], [1, 99])
            return inside & (p.across >= lo) & (p.across <= hi)
        return np.zeros(shape, bool)
