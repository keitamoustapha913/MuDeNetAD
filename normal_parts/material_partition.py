"""Predict vacancies and surplus material inside independently stable regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .material_balance import (
    MaterialBalance,
    boundaries,
    measure,
    project,
    rectangles,
    reduce_image,
)


def spread(data, boxes):
    variability = data.var(0)
    expected = measure(variability[None], boxes)[0]
    return np.divide(
        measure(data, boxes).var(0),
        expected,
        out=np.full_like(expected, np.inf),
        where=expected > 1e-8,
    )


def support(train, boxes, fraction):
    """Trim inactive margins using the observed distribution of local variation."""
    variance = train.var(0)
    out = np.zeros_like(variance)
    for y, Y, x, X in boxes:
        patch = variance[y:Y, x:X]

        def extent(profile):
            cumulative = profile.cumsum()
            lo, hi = np.searchsorted(
                cumulative, cumulative[-1] * np.array([fraction, 1 - fraction])
            )
            return slice(lo, hi + 1)

        out[y:Y, x:X][extent(patch.sum(1)), extent(patch.sum(0))] = 1
    return out


@dataclass
class MaterialPartition:
    net: MaterialBalance
    boxes: list
    grid: tuple
    flip: bool
    limits: np.ndarray
    footprints: dict
    evidence: dict

    @classmethod
    def learn(cls, train, val, seed):
        model = MaterialBalance.learn(train, seed)
        a, b = map(model.response, (train, val))
        rows, cols = (
            boundaries(a, 2, consolidate=True),
            boundaries(a, 1, consolidate=True),
        )
        if not rows or not cols:
            return None
        grid = a.shape[1:]
        boxes = rectangles(grid, rows, cols)
        ratios = spread(b, boxes)
        if ratios.max() >= 1:
            return None
        flip = bool(a.mean() > 0.5)
        if flip:
            a, b = 1 - a, 1 - b
        amt = measure(a, boxes)
        normal = np.median(amt, 0)
        if np.any(normal <= 0):
            return None
        low, high = np.percentile(measure(b, boxes) / normal, [0, 100])
        # Include the observed normal range and the nearest integer count boundary.
        bounds = np.stack([min(0.5, low) * normal, max(1.5, high) * normal])
        footprints = {str(f): support(a, boxes, f) for f in (0.005, 0.01, 0.025, 0.05)}
        return cls(
            model,
            boxes,
            grid,
            flip,
            bounds,
            footprints,
            {
                "rows": rows,
                "cols": cols,
                "spread": ratios.tolist(),
                "mass_fraction": float(np.median(normal) / np.prod(grid)),
                "range": [float(low), float(high)],
            },
        )

    def masks(self, image):
        small = self.net.response(reduce_image(image)[None])
        value = measure(1 - small if self.flip else small, self.boxes)[0]
        low, high = self.limits
        shape = image.shape[:2]
        missing = project(self.boxes, value < low, shape, self.grid)
        extra = project(self.boxes, value > high, shape, self.grid)
        visible = self.net.response(image[None])[0]
        observed = (1 - visible if self.flip else visible) > 0.5
        detected = extra & observed
        out = {"whole": missing | extra, "direction": missing | detected}
        for key, footprint in self.footprints.items():
            inside = cv.resize(footprint, shape[::-1]) > 0.5
            out[key] = (missing & inside) | detected
        return out
