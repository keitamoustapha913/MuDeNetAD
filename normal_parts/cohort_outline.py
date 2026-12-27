"""Refine confident second-surface proposals using nearby color variation."""

import cv2 as cv
import numpy as np

from .cohort import nearby, options, outline
from .habitat import descriptor, select_focus


def eligible(values, cut, area, prior_area, margin=1.5, ratio=4):
    return (
        values[2] > margin * cut[2]
        and select_focus(values, cut) is not None
        and area > ratio * prior_area
    )


def unusual(image, mask):
    ring = cv.dilate(np.uint8(mask), np.ones((31, 31), "B")).astype(bool) & ~mask
    if ring.sum() < 4:
        return None
    pixels = image[ring].astype("f")
    inverse = np.linalg.inv(np.cov(pixels.T) + np.eye(3) * 9)
    z = image - pixels.mean(0)
    return np.sqrt(np.maximum(0, ((z @ inverse) * z).sum(2)))


def trace(distance, mask, threshold=None):
    if distance is None or not mask.any():
        return np.zeros_like(mask)
    if threshold is None:
        sample = distance[mask]
        largest = sample.max()
        if largest <= 0:
            return np.zeros_like(mask)
        split = cv.threshold(np.uint8(sample * 255 / largest), 0, 255, cv.THRESH_OTSU)[
            0
        ]
        threshold = max(2.5, split * largest / 255)
    _, labels = cv.connectedComponents(np.uint8(distance > threshold))
    votes = np.bincount(labels[mask], minlength=1)
    votes[0] = 0
    if not votes.any():
        return np.zeros_like(mask)
    found = labels == votes.argmax()
    return cv.dilate(
        found.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    ).astype(bool)


def predict(pair, sub, cut, image, prior, *, contour_net=None):
    around = nearby(sub)
    opts = options(pair, sub, around, descriptor(image)[around])
    if not opts:
        return prior
    values = [v for v, _ in opts]
    if values[2] <= 1.5 * cut[2]:
        return prior
    mask = outline(image, opts[2][1])
    if not eligible(values, cut, mask.sum(), prior.sum()):
        return prior
    if contour_net is None:
        result = trace(unusual(image, mask), mask)
    else:
        from .contour_transfer import predict as refine

        result = refine(contour_net, image, mask, bridge=True)
    return result if result.any() else prior
