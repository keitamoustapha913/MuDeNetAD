"""Learn relative material coverage and attachment positions between linked landmarks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .code_pixels import bins
from .context_absence import complete, envelope


@dataclass
class Span:
    origin: np.ndarray
    axis: np.ndarray
    normal: np.ndarray
    half: int

    @classmethod
    def locate(cls, centers, points, half):
        a, b = points[linear_sum_assignment(cdist(centers, points))[1]]
        axis = b - a
        length = np.linalg.norm(axis)
        if length < 1:
            raise ValueError("Degenerate landmark pair")
        return cls(a, axis, np.array([-axis[1], axis[0]]) / length, half)

    def sample(self, mask):
        v, u = np.mgrid[-self.half : self.half + 1, 0:161]
        grid = self.origin + u[..., None] / 160 * self.axis + v[..., None] * self.normal
        return cv.remap(np.uint8(mask), np.float32(grid), None, cv.INTER_NEAREST) > 0

    def project(self, shape, mask):
        y, x = np.ogrid[: shape[0], : shape[1]]
        x = x - self.origin[0]
        y = y - self.origin[1]
        u = (x * self.axis[0] + y * self.axis[1]) * 160 / (self.axis @ self.axis)
        v = x * self.normal[0] + y * self.normal[1] + self.half
        return (
            cv.remap(np.uint8(mask), np.float32(u), np.float32(v), cv.INTER_NEAREST) > 0
        )


def interval(samples):
    widths = np.median(samples.sum(1), axis=0)
    mid = len(widths) // 2
    if not widths[mid]:
        return None
    broad = np.flatnonzero(widths > 2 * widths[mid])
    if not np.any(broad < mid) or not np.any(broad > mid):
        return None
    lo = 1 + int(broad[broad < mid].max())
    hi = int(broad[broad > mid].min())
    return (lo, hi) if hi - lo >= len(widths) // 2 else None


def describe(mask, interval):
    lo, hi = interval
    v = np.arange(mask.shape[0]) - mask.shape[0] // 2
    step = max(1, (hi - lo) // 12)

    def center(m):
        return float(np.median(v[np.where(m)[0]])) if m.any() else 0.0

    anchors = [mask[:, :lo], mask[:, hi:]]
    ends = [mask[:, lo + step : lo + 2 * step], mask[:, hi - 2 * step : hi - step]]
    offset = np.array([center(m) for m in anchors])
    position = np.array([center(m) for m in ends]) - offset
    size = np.array([m.sum() / m.shape[1] for m in anchors])
    width = np.median(mask[:, lo:hi].sum(0))
    return np.stack([position, size, offset]), float(width)


@dataclass
class Agreement:
    net: nn.Module
    scale: np.ndarray

    @classmethod
    def fit(cls, values, seed):
        scale = values.std(0).clip(1)
        x = torch.tensor(values / scale, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(2, 32),
                nn.SiLU(),
                nn.Linear(32, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(300):
                batch = x[torch.randint(len(x), (128,))]
                loss = (
                    (net(batch.transpose(1, 2)).squeeze(-1) - batch[:, 0].flip(1))
                    .square()
                    .mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), scale)

    @torch.no_grad()
    def error(self, values):
        x = torch.tensor(values / self.scale, dtype=torch.float32)
        return np.abs(
            self.net(x.T).numpy().ravel()[::-1] * self.scale[0] - values[0]
        ).max()


@dataclass
class MaterialSpan:
    centers: np.ndarray
    colors: np.ndarray
    half: int
    bounds: tuple
    samples: np.ndarray
    desc: np.ndarray
    width: tuple
    model: Agreement
    limit: float
    evidence: tuple

    @classmethod
    def learn(cls, code, colors, train, val, rows, seed, *, shuffle=False):
        if len(code.networks) != 2 or len(code.centers) != 2:
            return None
        half = 2 * code.radius

        def sample(im, row):
            frame = Span.locate(code.centers, row[:-1, :2], half)
            return frame.sample(colors[bins(im)])

        masks = np.stack(
            [sample(im, row) for im, row in zip(train, rows["train"], strict=True)]
        )
        bounds = interval(masks)
        if bounds is None:
            return None
        data = [describe(m, bounds) for m in masks]
        checks = [
            describe(sample(im, row), bounds)
            for im, row in zip(val, rows["val"], strict=True)
        ]
        widths = [w for _, w in data + checks]
        if min(widths) <= 0:
            return None
        desc = np.stack([d for d, _ in data])
        values = desc[:, :2].copy()
        if shuffle:
            values[:, :, 1] = np.random.default_rng(seed).permutation(values[:, :, 1])
        model = Agreement.fit(values, seed)
        errors = np.array([model.error(d[:2]) for d, _ in checks])
        baseline = np.array([abs(d[0] - values[:, 0].mean(0)).max() for d, _ in checks])
        evidence = (float(np.mean(errors**2)), float(np.mean(baseline**2)))
        limit = float(max(model.error(d[:2]) for d, _ in data + checks))
        return cls(
            code.centers,
            colors,
            half,
            bounds,
            masks,
            desc,
            (min(widths), max(widths)),
            model,
            limit,
            evidence,
        )

    def inspect(self, image, row, threshold, *, hull=False):
        if not complete(row[:-1, 2], threshold):
            return None
        frame = Span.locate(self.centers, row[:-1, :2], self.half)
        mask = frame.sample(self.colors[bins(image)])
        d, w = describe(mask, self.bounds)
        error = self.model.error(d[:2])
        lo, hi = self.bounds
        count = round(np.sqrt(len(self.desc)))

        def estimate(ids):
            area = envelope(self.samples[ids, :, lo:hi].sum(0))
            if hull and area.any():
                xy = cv.findNonZero(np.uint8(area))
                area = (
                    cv.fillConvexPoly(
                        np.zeros_like(area, np.uint8), cv.convexHull(xy), 1
                    )
                    > 0
                )
            return np.pad(area, ((0, 0), (lo, mask.shape[1] - hi)))

        size = ((self.desc[:, 1] - d[1]) / self.desc[:, 1].std(0).clip(1)) ** 2
        if w < self.width[0]:
            kind = "missing"
            region = estimate(size.sum(1).argsort()[:count])
        elif w > self.width[1]:
            kind = "extra"
            region = mask.copy()
        elif self.evidence[0] < self.evidence[1] and error > self.limit:
            kind = "position"
            distance = (
                size + ((self.desc[:, 0] - d[0]) / self.desc[:, 0].std(0).clip(1)) ** 2
            )
            region = np.logical_or.reduce(
                [estimate(dist.argsort()[:count]) for dist in distance.T]
            )
        else:
            return None
        region[:, :lo] = False
        region[:, hi:] = False
        return kind, frame.project(image.shape[:2], region)
