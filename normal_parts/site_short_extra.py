"""Separate an undersized extra part from a duplicate of a normal size."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import extent_dense
from .texture_residual import hull


def strength(span, record):
    scores, lengths, grids = record
    expected, tolerance, _ = span.limits
    if len(scores) < 3 or scores[2] <= span.weak:
        return -np.inf
    # The endpoint network ignores the first twelve columns of each crop.
    minimum = min(expected) - tolerance
    if not 12 < lengths[2] < minimum or min(lengths[:2]) < minimum:
        return -np.inf
    mid = grids.shape[1] // 2
    axis = grids[2, mid, : lengths[2]]
    for grid, length in zip(grids[:2], lengths[:2], strict=True):
        delta = axis[:, None] - grid[None, mid, :length]
        if np.linalg.norm(delta, axis=2).min() <= span.dense[3]:
            return -np.inf
    return float(scores[2])


def project(shape, span, record):
    """Compress the learned silhouette along the detected axis only."""
    _, lengths, grids = record
    grid = grids[2]
    index = np.argmin(span.limits[0])
    pattern = span.dense[-1][index]
    ratio = lengths[2] / span.limits[0][index]
    start = grid[grid.shape[0] // 2, 0]
    axis = grid[grid.shape[0] // 2, 1] - start
    axis = axis / np.linalg.norm(axis)
    out = np.zeros(shape, "B")
    for contour in cv.findContours(pattern, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y = contour[:, 0].T
        points = grid[y, x]
        offsets = ((points - start) @ axis)[:, None] * axis
        cv.fillPoly(out, [np.rint(points + (ratio - 1) * offsets).astype("i")], 1)
    return out > 0


def refine(image, mask, scale):
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    r = round(scale)
    roi = np.s_[max(0, y - r) : y + h + r, max(0, x - r) : x + w + r]
    gray = cv.cvtColor(image[roi], cv.COLOR_BGR2GRAY)
    _, bright = cv.threshold(gray, 0, 1, cv.THRESH_OTSU)
    margin = max(1, round(scale / 10))
    size = 2 * margin + 1
    closed = cv.morphologyEx(bright, cv.MORPH_CLOSE, np.ones((size, size), "B"))
    _, labels = cv.connectedComponents(closed)
    counts = np.bincount(labels[mask[roi]], minlength=1)
    counts[0] = 0
    if not counts.any():
        return mask
    selected = labels == counts.argmax()
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    region = cv.dilate(hull(selected).astype("B"), kernel) > 0
    if region.sum() > 2 * mask.sum():
        return mask
    out = np.zeros_like(mask)
    out[roi] = region
    return out


@dataclass
class ShortExtra:
    limit: float

    @classmethod
    def learn(cls, span, validation):
        if span is None or not len(validation):
            return None
        values = [
            strength(span, extent_dense.observe(im, span.dense)) for im in validation
        ]
        return cls(max(span.weak, max(values)))

    def review(self, span, image, prior, record):
        if strength(span, record) <= self.limit:
            return prior
        mask = project(prior.shape, span, record)
        if not mask.any() or (prior & mask).sum() >= mask.sum() / 2:
            return prior
        return refine(image, mask, span.dense[3])

    def predict(self, span, image, prior):
        return self.review(span, image, prior, extent_dense.observe(image, span.dense))
