"""Refine coarse neural predictions using normal variation at each location."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_region_transfer import full


def appearance(im):
    x = cv.cvtColor(im, cv.COLOR_BGR2YCrCb).astype("f")

    def pool(a):
        return cv.resize(a, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)

    mean = pool(x)
    return np.dstack((mean, np.sqrt((pool(x * x) - mean * mean).clip(0))))


def distance(im, mean, scale):
    delta = (appearance(im) - mean) / scale.clip(2)
    return cv.blur(np.linalg.norm(delta, axis=-1), (3, 3))


@dataclass
class FineSupport:
    names = ("fine85", "fine95", "fine90")
    mean: np.ndarray
    scale: np.ndarray
    cuts: np.ndarray

    @classmethod
    def learn(cls, train, val):
        total = square = 0
        for im in train:
            x = appearance(im)
            total = total + x
            square = square + x * x
        mean = total / len(train)
        scale = np.sqrt((square / len(train) - mean * mean).clip(0))
        held = np.stack([distance(im, mean, scale) for im in val])
        return cls(mean, scale, np.percentile(held, [85, 95, 90]))

    def options(self, im, prior, base, patch):
        # Later inventory or relation checks can deliberately flag normal-looking pixels.
        if (
            not prior.any()
            or not np.array_equal(prior, base)
            or not np.array_equal(prior, patch)
        ):
            return [prior] * len(self.names)
        field = distance(im, self.mean, self.scale)
        return [prior & full(field > cut, prior.shape) for cut in self.cuts]
