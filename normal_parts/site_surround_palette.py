"""Condition the normal color distribution on a learned code for nearby material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def surroundings(image):
    """Average an 11-pixel square excluding the center three by three."""

    def total(size):
        return cv.boxFilter(image, cv.CV_32S, (size, size), normalize=False)

    mean = (total(11) - total(3)) // 112
    b, g, r = cv.split(mean >> 3)
    return (b * 32 + g) * 32 + r


@dataclass
class MaterialCodes:
    lookup: np.ndarray

    @classmethod
    def learn(cls, images):
        samples = np.concatenate(
            [surroundings(image)[::12, ::12].ravel() for image in images]
        )
        levels = np.indices((32, 32, 32), dtype=np.float32).reshape(3, -1).T.copy()
        train = levels[samples]
        count = min(32, len(np.unique(samples)))
        cv.setRNGSeed(42)
        _, _, centers = cv.kmeans(
            train,
            count,
            None,
            (cv.TERM_CRITERIA_MAX_ITER, 25, 0),
            1,
            cv.KMEANS_PP_CENTERS,
        )
        _, nearest = cv.batchDistance(
            levels, centers, cv.CV_32F, normType=cv.NORM_L2, K=1
        )
        return cls(nearest.ravel())

    def indices(self, image):
        return self.lookup[surroundings(image)]
