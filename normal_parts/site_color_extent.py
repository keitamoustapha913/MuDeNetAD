"""Grow a high-confidence color anomaly to the neural decision boundary."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .colour_support import code, table
from .remnant import largest


def close(mask):
    return cv.morphologyEx(mask.astype("B"), cv.MORPH_CLOSE, np.ones((7, 7), "B")) > 0


def core(field):
    return largest(close(field > 2))


def extend(field, seed):
    if not seed.any():
        return seed
    labels = cv.connectedComponents(close((field > 0) | seed).astype("B"))[1]
    return labels == labels[seed][0]


@dataclass
class ColorExtent:
    logits: np.ndarray
    limit: int

    @classmethod
    def learn(cls, train, validation, seed):
        if not len(train) or not len(validation):
            return None
        hist = np.zeros((64,) * 3, np.int64)
        for im in train:
            b, g, r = code(im)
            ids = b.astype("i") * 4096 + g.astype("i") * 64 + r
            hist += np.bincount(ids.ravel(), minlength=hist.size).reshape(hist.shape)
        logits = table(hist, seed)
        limit = max(int(core(logits[code(im)]).sum()) for im in validation)
        return cls(logits, 2 * limit)

    def predict(self, image, prior):
        field = self.logits[code(image)]
        seed = core(field)
        if seed.sum() <= self.limit:
            return prior
        return extend(field, seed)
