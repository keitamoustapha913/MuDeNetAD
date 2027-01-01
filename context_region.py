"""Measure connected evidence and account for recurring high scores."""

import cv2 as cv
import numpy as np


def regions(field, level):
    count, labels = cv.connectedComponents((field > level).astype("uint8"))
    mass = np.bincount(
        labels.ravel(), weights=(field - level).clip(0).ravel(), minlength=count
    )
    mass[0] = 0
    return labels, mass


class RegionRule:
    def __init__(self, held, spatial):
        self.level = float(np.quantile(held, 0.995))
        if spatial:
            # Reduce the influence of positions that often look surprising.
            self.level = np.maximum(self.level, np.quantile(held, 0.95, axis=0))
        self.limit = max(regions(field, self.level)[1].max() for field in held)

    def predict(self, field):
        labels, mass = regions(field, self.level)
        return (mass > self.limit)[labels]
