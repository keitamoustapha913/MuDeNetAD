"""Estimate displacement along a learned material boundary's distance field."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def distance(mask):
    return cv.distanceTransform(np.uint8(~mask), cv.DIST_L2, 5)


@dataclass
class MaterialInterface:
    support: np.ndarray
    levels: np.ndarray
    low: int
    high: int
    error: float

    @classmethod
    def learn(cls, group, validation):
        a, b = group
        if not a.any() or not b.any() or (a & b).any() or not len(validation):
            return None
        support = a | b
        levels = np.rint((distance(a) - distance(b))[support]).astype(int)
        model = cls(support, levels, 0, 0, 0.0)
        cuts, errors = zip(*(model.measure(p) for p in validation))
        if min(cuts) <= levels.min() or max(cuts) > levels.max():
            return None
        model.low, model.high = min(cuts), max(cuts)
        model.error = max(errors)
        return model

    def measure(self, probability):
        """Find the cut with least probability mass on the wrong side."""
        a, b = probability[self.support].T
        start = self.levels.min()
        gain = np.bincount(self.levels - start, weights=a - b)
        cut = int(start + np.r_[0, gain.cumsum()].argmax())
        loss = np.where(self.levels < cut, b, a).sum()
        total = (a + b).sum()
        return cut, float(loss / total) if total else 1.0

    def predict(self, probability):
        cut, error = self.measure(probability)
        if error > self.error or self.low <= cut <= self.high:
            return None
        # An offset is ambiguous if one side is thinner than the span of
        # normal boundary motion. Retain the original material decision.
        remaining = min(cut - self.levels.min(), self.levels.max() + 1 - cut)
        if remaining <= self.high - self.low:
            return None
        bound = np.clip(cut, self.low, self.high)
        band = np.zeros_like(self.support)
        band[self.support] = (self.levels < cut) != (self.levels < bound)
        return band if band.any() else None

    def report(self):
        return {"low": self.low, "high": self.high, "max_error": self.error}
