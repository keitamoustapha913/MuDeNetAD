"""Inspect bright ridges on surfaces intermittently covered by moving parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_exposure as exposure
from .site_cast import Cast
from .site_glint import Glint
from .site_highlight import Highlight


def peak(image, support):
    """Average two-sided contrast away from the boundary of the visible surface."""
    x, y, w, h = cv.boundingRect(support.region.astype("B"))
    sub = image[y : y + h, x : x + w]
    visible = support.region[y : y + h, x : x + w] & (sub.min(2) > support.cut)
    distance = cv.distanceTransform(np.pad(visible.astype("B"), 1), cv.DIST_L2, 5)
    radius = max(1, round(support.scale / 20))
    half = 4 * radius
    inside = distance[1:-1, 1:-1] > radius + half + 1
    if not inside.any():
        return 0.0, None

    gray = cv.cvtColor(sub, cv.COLOR_BGR2GRAY).astype("f")
    gray = cv.GaussianBlur(gray, (0, 0), radius / 4)

    def contrast(i, j):
        # The distance check excludes every rolled edge from eligible windows.
        a = np.roll(gray, (i, j), (0, 1))
        b = np.roll(gray, (-i, -j), (0, 1))
        return gray - np.maximum(a, b)

    t = round(radius / np.sqrt(2))
    directions = [(radius, 0), (0, radius), (t, t), (-t, t)]
    ridge = np.maximum.reduce([contrast(*d) for d in directions]).clip(0)
    field = cv.blur(ridge, (2 * half + 1,) * 2)
    field[~inside] = 0
    j, i = np.unravel_index(field.argmax(), field.shape)
    return float(field[j, i]), (j + y, i + x)


def nearby(mask, point, scale):
    """Bridge small gaps to identify the region, retaining only visible pixels."""
    r = max(1, round(scale / 20))
    joined = cv.dilate(mask.astype("B"), np.ones((2 * r + 1,) * 2, "B"))
    labels = cv.connectedComponents(joined)[1]
    label = labels[point]
    return mask & (labels == label) if label else np.zeros_like(mask)


@dataclass
class Shine:
    surface: exposure.Surface
    limit: float
    glint: Glint | None
    cast: Cast | None
    highlight: Highlight | None = None

    @classmethod
    def learn(cls, train, validation, seed, *, learned=False):
        if len(train) < 2 or not len(validation) or min(train.shape[1:3]) < 8:
            return None
        surface = exposure.learn(train, validation, seed)
        if surface is None:
            return None
        highlight = None
        if learned:
            highlight = Highlight.learn(train, validation, surface, seed)
            if highlight is None:
                return None
            limit = highlight.limit
        else:
            limit = max(
                peak(im, surface)[0] for group in (train, validation) for im in group
            )
        glint = Glint.learn(surface, train, validation, seed)
        cast = Cast.learn(glint, train, validation, seed)
        return cls(surface, limit, glint, cast, highlight)

    def predict(self, image, prior):
        if prior.any():
            return prior
        measure = self.highlight.peak if self.highlight is not None else peak
        score, point = measure(image, self.surface)
        if point is None or score <= self.limit:
            return prior
        if self.glint is not None:
            band = self.glint.options(image, prior)[0]
            if band.any():
                return self.cast.options(image, prior, band)[-1] if self.cast else band
        adjacent = exposure.options(self.surface, image, prior)[-1]
        if adjacent.any():
            return adjacent
        visible = self.surface.occupied & (image.min(2) > self.surface.cut)
        return nearby(visible, point, self.surface.scale)
