"""Recover less saturated material connected to a foreign-object warning."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_color_extent import close
from .texture_residual import hull


def chroma(image):
    blurred = cv.blur(image.astype("f"), (5, 5))
    return blurred - blurred.mean(2, keepdims=True)


def extend(prior, field, low, high, radius):
    # Allow short gaps from glare. Exclude the blur halo from the evidence.
    possible = close(field > low)
    _, labels = cv.connectedComponents((possible | prior).astype("B"))
    size = 2 * radius + 1
    window = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    near = cv.dilate(prior.astype("B"), window) > 0
    candidate = (labels == labels[prior][0]) & near
    if candidate.sum() > 2 * prior.sum():
        return prior
    halo = (
        cv.dilate(prior.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
        > 0
    )
    added = candidate & ~halo
    if not added.any() or (field[added] > high).mean() < 0.1:
        return prior
    return candidate


@dataclass
class ColorReach:
    reference: np.ndarray
    radius: int

    @classmethod
    def learn(cls, span, validation):
        if span is None or not len(validation):
            return None
        reference = np.concatenate(
            [chroma(im)[::8, ::8].reshape(-1, 3) for im in validation]
        )
        return cls(reference, max(1, round(2 * span.dense[3])))

    def predict(self, image, prior):
        if not prior.any() or cv.connectedComponents(prior.astype("B"))[0] != 2:
            return prior
        if prior.sum() < 2 / 3 * hull(prior).sum():
            return prior
        x = chroma(image)
        u = x[prior].mean(0)
        norm = np.linalg.norm(u)
        if norm < 1:
            return prior
        direction = u / norm
        low, high = np.percentile(self.reference @ direction, [99, 99.9])
        if norm < low * 0.5:
            return prior
        return extend(prior, x @ direction, low, high, self.radius)
