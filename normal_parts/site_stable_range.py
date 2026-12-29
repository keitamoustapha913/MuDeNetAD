"""Look for new edges and brightness changes in normally stable areas."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from torch import nn

from . import site_range_boundary


def features(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    detail = abs(gray - cv.GaussianBlur(gray, (9, 9), 2))
    return np.dstack((gray, cv.blur(gray, (7, 7)), detail))


@dataclass
class StableRange:
    low: np.ndarray
    high: np.ndarray
    limit: np.ndarray
    net: nn.Module | None = None

    @classmethod
    def learn(cls, train, validation, seed=42, mode="direct"):
        if not len(train) or not len(validation):
            raise ValueError(
                "Both healthy training and calibration examples are required"
            )
        low = features(train[0])
        high = low.copy()
        for image in train[1:]:
            values = features(image)
            np.minimum(low, values, out=low)
            np.maximum(high, values, out=high)

        # Allow a two-pixel shift before treating a value as unfamiliar.
        kernel = np.ones((5, 5), np.uint8)
        model = cls(
            cv.erode(low, kernel), cv.dilate(high, kernel), np.full(3, 0.01, np.float32)
        )
        for image in validation:
            peak = model.deviation(image).max(axis=(0, 1))
            np.maximum(model.limit, peak, out=model.limit)
        if mode == "learned":
            # Use disjoint photos for reference ranges and synthetic marks.
            n = min(75, len(train) // 2)
            if not n:
                raise ValueError("Boundary training needs at least two images")
            reference = cls.learn(train[:-n], validation[:1])
            model.net = site_range_boundary.fit(reference, train[-n:], seed)
        elif mode != "direct":
            raise ValueError("Expected direct or learned boundary")
        return model

    def deviation(self, image):
        values = features(image)
        excess = np.maximum(values - self.high, self.low - values)
        # Downweight locations where normal contents already vary widely.
        return cv.blur((excess / (self.high - self.low + 10)).clip(0), (5, 5))

    def predict(self, image, prior):
        if prior.any():
            return prior
        score = (self.deviation(image) / self.limit).max(axis=2)
        strong = score > 1.5
        if not strong.any():
            return prior
        # Include faint edges only when connected to a strong change.
        support = score > 0.25
        if self.net is not None:
            learned = site_range_boundary.boundary(self.net, self, image)
            if (strong & learned).any():
                support = learned
                strong &= support
        _, labels = cv.connectedComponents(support.astype(np.uint8))
        return np.isin(labels, np.unique(labels[strong]))
