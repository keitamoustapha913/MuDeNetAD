"""Discover repeatable local motifs without prescribing a circular profile."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist

from .mobile_parts import gray_grid, ranked


def symmetric(a):
    """Average over reflections and quarter turns of square patches."""
    b = (a + a[..., ::-1, :] + a[..., ::-1] + a[..., ::-1, ::-1]) / 4
    return (b + b.swapaxes(-1, -2)) / 2


def motifs(views, radius):
    width = 2 * radius + 1
    patches = np.vstack(
        [
            np.lib.stride_tricks.sliding_window_view(v, (width, width))[
                ::2, ::2
            ].reshape(-1, width, width)
            for v in views
        ]
    )
    patches -= patches.mean((1, 2), keepdims=True)
    pooled = symmetric(patches).reshape(len(patches), -1)
    strength = np.linalg.norm(pooled, axis=1)
    ratio = strength / np.maximum(
        np.linalg.norm(patches.reshape(len(patches), -1), axis=1), 1
    )
    order = np.argsort(-(strength * ratio**3))
    pooled /= strength.clip(1)[:, None]
    selected = []
    for i in order[:1000]:
        if strength[i] < 1 or (
            selected and (np.stack(selected) @ pooled[i]).max() > 0.65
        ):
            continue
        selected.append(pooled[i])
        yield pooled[i].reshape(width, width)
        if len(selected) == 12:
            break


def deviation(view, width):
    window = (width, width)
    return np.sqrt((cv.blur(view**2, window) - cv.blur(view, window) ** 2).clip(0))


def population(fields, radius):
    spread = fields.std()
    if spread < 1e-6:
        return None
    peaks = np.stack([ranked(z, radius, 20, z.shape) for z in fields])
    n = int(np.isfinite(peaks[:, :, 2]).sum(1).min())
    if n < 3:
        return None
    scores = peaks[:, :n, 2]
    gap = (
        (np.quantile(scores[:, 1:-1], 0.1, 0) - np.quantile(scores[:, 2:], 0.9, 0))
        * np.sqrt(np.arange(2, n))
        / spread
    )
    if gap.max() <= 0:
        return None
    count = int(gap.argmax()) + 2
    xy = peaks[:, :count, :2]
    drift = np.median(
        [cdist(p, q).min(1) for p, q in zip(xy, np.roll(xy, 1, axis=0), strict=True)]
    )
    if drift <= radius:
        return None
    return float(gap.max()), count


def recurring_groups(points):
    """Combine stable constellations of peaks into one training target each."""
    n, k, _ = points.shape
    if k < 4:
        return None
    dist = np.linalg.norm(points[:, :, None] - points[:, None], axis=-1)
    nearest = np.sort(dist, axis=2)[:, :, 1]
    lo, hi = np.quantile(nearest, [0.05, 0.95])
    # Allow one grid cell of quantization in each coordinate.
    if lo <= 0 or hi - lo > np.sqrt(2):
        return None
    grouped = []
    indices = []
    for i, (row, d) in enumerate(zip(points, dist, strict=True)):
        adjacent = (d > 0) & (abs(d - np.median(nearest)) <= np.sqrt(2))
        remaining = set(range(k))
        groups = []
        while remaining:
            members = {remaining.pop()}
            while more := remaining.intersection(
                np.flatnonzero(adjacent[list(members)].any(0))
            ):
                members.update(more)
                remaining.difference_update(more)
            groups.append(sorted(members))
        if (
            len(groups) < 2
            or min(map(len, groups)) < 2
            or len(set(map(len, groups))) != 1
        ):
            continue
        indices.append(i)
        grouped.append(row[groups].mean(1))
    if len(grouped) < 0.9 * n or len(set(map(len, grouped))) != 1:
        return None
    return indices, np.stack(grouped)


@dataclass
class PatchSearch:
    kernel: np.ndarray
    floor: float
    count: int
    peaks_per_part: int = 1

    @property
    def outer(self):
        # Estimate support scale directly from the learned filter energy.
        r = len(self.kernel) // 2
        y, x = np.mgrid[-r : r + 1, -r : r + 1]
        return max(1, round(np.sqrt(np.average(x * x + y * y, weights=self.kernel**2))))

    def _peaks(self, view, shape):
        response = cv.filter2D(view, -1, self.kernel)
        if self.floor > 0:
            response /= deviation(view, len(self.kernel)) + self.floor
        return ranked(response, len(self.kernel) // 2, self.count, shape)

    def locate(self, im):
        return self._peaks(gray_grid(im), im.shape)

    @classmethod
    def learn(cls, normal):
        if len(normal) < 32:
            return None
        subset = np.arange(0, len(normal), len(normal) // 24)[:24]
        views = [gray_grid(normal[i]) for i in subset]
        best = None
        high = 0.0
        for r in (4, 6, 8, 10, 12):
            if min(views[0].shape) < 2 * r + 1:
                continue
            dev = np.stack([deviation(im, 2 * r + 1) for im in views])
            floor = float(dev.mean() * 0.5)
            if floor <= 0:
                continue
            for weight in motifs(views, r):
                raw = np.stack([cv.filter2D(im, -1, weight) for im in views])
                for fields, limit in ((raw, 0.0), (raw / (dev + floor), floor)):
                    candidate = population(fields, r)
                    if candidate and candidate[0] > high:
                        high, count = candidate
                        best = cls(weight.copy(), limit, count)
        if best is None:
            return None
        held = [
            gray_grid(normal[i]) for i in np.setdiff1d(np.arange(len(normal)), subset)
        ]
        rows = np.stack([best._peaks(im, im.shape) for im in held])
        if not np.isfinite(rows).all() or np.quantile(
            rows[:, -2, 2], 0.1
        ) <= np.quantile(rows[:, -1, 2], 0.9):
            return None
        # A visual part can contain several peaks with fixed spacing.
        # Fit a new template at their centroid, then verify it on the other views.
        grouped = recurring_groups(rows[:, :-1, :2])
        if grouped is not None:
            valid, grouped = grouped
            radius = len(best.kernel) // 2 + round(
                np.median(
                    np.linalg.norm(
                        rows[valid, :-1, None, :2] - grouped[:, None], axis=-1
                    ).min(-1)
                )
            )
            size = 2 * radius + 1
            samples = np.stack(
                [
                    cv.getRectSubPix(im, (size, size), tuple((p - 0.5).astype("f")))
                    for im, row in zip((held[i] for i in valid), grouped, strict=True)
                    for p in row
                ]
            )
            kernel = symmetric(np.median(samples, axis=0))
            kernel -= kernel.mean()
            norm = np.linalg.norm(kernel)
            if norm >= 1:
                model = cls(
                    kernel / norm,
                    best.floor,
                    grouped.shape[1],
                    best.count // grouped.shape[1],
                )
                scores = np.stack([model._peaks(im, im.shape)[:, -1] for im in views])
                if np.isfinite(scores).all() and np.quantile(
                    scores[:, -2], 0.1
                ) > np.quantile(scores[:, -1], 0.9):
                    return model
        width = len(best.kernel)
        crops = np.stack(
            [
                cv.getRectSubPix(im, (width, width), tuple((p[:2] - 0.5).astype("f")))
                for im, row in zip(held, rows, strict=True)
                for p in row[:-1]
            ]
        )
        template = symmetric(np.median(crops, axis=0))
        template -= template.mean()
        norm = np.linalg.norm(template)
        if norm < 1:
            return None
        best.kernel = template / norm
        return best
