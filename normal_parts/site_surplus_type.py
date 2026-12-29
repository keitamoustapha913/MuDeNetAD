"""Refine a surplus warning using the learned identities of mobile components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial.distance import pdist

from .peak_set import outline
from .site_correspond import embed
from .site_partial_component import candidates


def partition(bank):
    """Split along the dominant direction of the healthy set embeddings."""
    center = bank.mean((0, 1))
    _, _, axes = np.linalg.svd(
        (bank - center).reshape(-1, bank.shape[-1]), full_matrices=False
    )
    return center, axes[0]


def stamp(mask, shape, x, y):
    height, width = shape.shape
    x0, y0 = int(x) - width // 2, int(y) - height // 2
    left, top = max(0, x0), max(0, y0)
    right, bottom = min(mask.shape[1], x0 + width), min(mask.shape[0], y0 + height)
    if left < right and top < bottom:
        mask[top:bottom, left:right] |= shape[
            top - y0 : bottom - y0, left - x0 : right - x0
        ]


def templates(train, points, labels, side):
    crops = []
    for im, row in zip(train, points, strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        crops.extend(
            cv.getRectSubPix(gray, (side, side), (float(x), float(y))) for x, y in row
        )
    data = np.stack(crops)
    result = []
    for label in (False, True):
        median = np.median(data[labels.ravel() == label], axis=0).astype("B")
        _, mask = cv.threshold(median, 0, 1, cv.THRESH_OTSU)
        if not mask.any() or mask[0].mean() > 0.5:
            return None
        result.append(mask > 0)
    return result


@dataclass
class SurplusType:
    center: np.ndarray
    axis: np.ndarray
    expected: np.ndarray
    shapes: list[np.ndarray]
    separation: float

    @classmethod
    def learn(cls, model, train, validation):
        k = model.population.count
        if k < 2 or not model.encoders or not len(train) or not len(validation):
            return None
        net, bank, _ = model.encoders[0]
        center, axis = partition(bank)
        rows, crops = candidates(model, train)
        labels = (embed(net, crops) - center) @ axis > 0
        labels = labels[:, :k]
        counts = labels.sum(1)
        mode = np.bincount(counts).argmax()
        if mode in (0, k) or (counts == mode).mean() < 0.95:
            return None
        _, check = candidates(model, validation)
        valid = (embed(net, check) - center) @ axis > 0
        if (valid[:, :k].sum(1) == mode).mean() < 0.95:
            return None
        points = rows[:, :k, 1:]
        shapes = templates(train, points, labels, len(model.pattern) | 1)
        if shapes is None:
            return None
        separation = np.quantile([pdist(row).min() for row in points], 0.01)
        return cls(center, axis, np.array([k - mode, mode]), shapes, float(separation))

    def predict(self, model, image, prior):
        if not prior.any():
            return prior
        rows, crops = candidates(model, [image])
        pop = model.population
        active = rows[0, :, 0] > pop.cutoff
        if active.sum() <= pop.count:
            return prior
        original = outline(pop, model.boundary, rows[0], active)
        if not np.array_equal(prior, original):
            return prior
        points = rows[0, active, 1:]
        if pdist(points).min() < self.separation:
            return prior
        net = model.encoders[0][0]
        codes = embed(net, crops)[0, active]
        labels = ((codes - self.center) @ self.axis > 0).astype(int)
        delta = np.bincount(labels, minlength=2) - self.expected
        if (delta < 0).any():
            return prior
        result = np.zeros_like(prior)
        for (x, y), label in zip(points, labels, strict=True):
            if delta[label] > 0:
                stamp(result, self.shapes[label], x, y)
        return result if result.any() else prior
