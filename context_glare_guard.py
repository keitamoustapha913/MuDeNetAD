"""Restrict a bright warning to regions exceeding normal local intensity."""

import cv2 as cv
import numpy as np

from context_density import project
from context_glare import scales


def limits(normal, channel=2):
    maxima = np.asarray([float(x[:, :, channel].max()) for x in normal])
    peak = float(maxima.max())
    return peak, float(peak + (peak - np.median(maxima)) / 2)


def restrict(mask, local, threshold):
    count, labels = cv.connectedComponents(mask.astype("uint8"))
    keep = np.zeros(count, bool)
    keep[labels[local > threshold]] = True
    keep[0] = False
    return keep[labels]


class GuardedBrightness:
    def __init__(self, review, limit):
        self.review = review
        self.limit = limit

    def predict(self, image, shape):
        x = scales(image)
        local = (
            excess(x, self.limit)
            if np.ndim(self.limit)
            else x[:, :, 2].numpy() - self.limit
        )
        return project(restrict(self.review.options(x)[-1], local, 0), shape)


def excess(x, thresholds):
    levels = np.asarray(thresholds, dtype=float)
    active = np.isfinite(levels)
    if not active.any():
        return np.zeros(x.shape[:2])
    return np.min((x.numpy() - levels)[:, :, active], axis=-1)


def usable(thresholds):
    peak, margin = thresholds
    return [
        [v if h < 1 else None for v, h in zip(row, peak, strict=True)]
        for row in (peak, margin)
    ]
