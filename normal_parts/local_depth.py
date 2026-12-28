"""Measure local silhouette loss relative to normal variation at each pixel."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .outline_distance import gray


def depth(outline, image):
    return np.where(
        gray(image) <= outline.threshold, outline.estimate(image).clip(0, 5), 0
    )


def scores(field, spread, width):
    result = {}
    for name, value in (("raw", field), ("scaled", field / (spread + 0.25))):
        score = cv.boxFilter(value**2, -1, (width, width), normalize=False)
        _, peak, _, point = cv.minMaxLoc(score)
        result[name] = (peak, point)
    return result


def segment(field, point, width):
    x, y = point
    r = width // 2
    roi = np.s_[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    sums = np.bincount(labels[roi].ravel(), weights=(field[roi] ** 2).ravel())
    sums[0] = 0
    return labels == sums.argmax() if sums.max() > 0 else np.zeros_like(field, bool)


@dataclass
class LocalDepth:
    outline: object
    spread: np.ndarray
    limits: dict
    width: int

    @classmethod
    def learn(cls, outline, train, val):
        if outline is None:
            return None
        width = 2 * round(max(train.shape[1:3]) / 20) + 1
        moment = np.zeros(train.shape[1:3], np.float64)
        for im in train:
            moment += depth(outline, im) ** 2
        spread = np.sqrt(moment / len(train)).astype("f")
        limits = {"raw": 0.0, "scaled": 0.0}
        for im in val:
            for name, (peak, _) in scores(depth(outline, im), spread, width).items():
                limits[name] = max(limits[name], peak)
        return cls(outline, spread, limits, width)

    def masks(self, image):
        field = depth(self.outline, image)
        values = scores(field, self.spread, self.width)
        blank = np.zeros_like(field, bool)
        masks = {}
        for name, (peak, point) in values.items():
            masks[name] = (
                segment(field, point, self.width) if peak > self.limits[name] else blank
            )
        masks["joint"] = (
            masks["scaled"] if (masks["raw"] & masks["scaled"]).any() else blank
        )
        for size in (3, 5, 7, 9):
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
            masks[f"grow{size}"] = cv.dilate(np.uint8(masks["joint"]), kernel) > 0
        return masks


def constrain(field, prior):
    """Keep the original region close to gaps already supported by the mask."""
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    area = np.bincount(labels.ravel())
    covered = np.bincount(labels[prior], minlength=len(area))
    covered[0] = 0
    gap = ((covered > 0.5 * area) & (area > 10))[labels]
    near = (
        cv.dilate(np.uint8(gap), cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15)))
        > 0
    )
    trimmed = prior & near & (field > -0.5)
    return trimmed if trimmed.sum() > 0.5 * prior.sum() else prior


def typical_peak(outline, validation):
    """Typical maximum apparent loss due to healthy boundary variation."""
    peaks = [depth(outline, image).max() for image in validation]
    return float(np.median(peaks)) if peaks else None


def near_core(mask, field, limit, width):
    """Trim shallow extensions while preserving a margin around deep losses."""
    core = mask & (field > limit)
    if not core.any():
        return mask
    diameter = 2 * max(1, round(width / 10)) + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (diameter, diameter))
    return mask & (cv.dilate(core.astype("uint8"), kernel) > 0)
