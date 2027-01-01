"""Confirm spatial warnings against the low end of normal local brightness."""

import cv2 as cv
import numpy as np

from context_absence import AbsenceReview, gray, register, view
from context_density import project


def deficit(ref, low, image):
    aligned, shift = register(gray(image), ref)
    return np.maximum(0, low - view(aligned)[:, :, -1]), shift


def retain(mask, delta, limit):
    count, labels = cv.connectedComponents(mask.astype("uint8"))
    sums = np.bincount(labels.ravel(), weights=delta.ravel(), minlength=count)
    sums[0] = 0
    return (sums > limit)[labels]


class ConfirmAbsence(AbsenceReview):
    def __init__(self, ref, bank, valid, seed):
        super().__init__(ref, bank, valid, seed)
        self.low = bank[:, :, :, -1].amin(0).numpy()
        fields = [deficit(ref, self.low, x)[0] for x in valid]
        self.limit = max(float(cv.blur(x, (7, 7)).max()) for x in fields)
        self.mass = max(float(x.sum()) for x in fields)

    def options(self, image, shape):
        f, (u, v) = self.field(image)
        mask = self.rule.predict(f)
        if not mask.any():
            return [np.zeros(shape, bool)] * 3
        delta, _ = deficit(self.ref, self.low, image)
        level = cv.blur(delta, (7, 7))
        local = self.ref > cv.blur(self.ref, (11, 11))
        parts = (
            mask,
            retain(mask, (level > self.limit).astype("f"), 0),
            retain(mask, delta, self.mass),
        )
        return [
            project(
                cv.warpAffine(
                    (part & local).astype("uint8"),
                    np.float32([[1, 0, -u], [0, 1, -v]]),
                    f.shape[::-1],
                ),
                shape,
            )
            for part in parts
        ]

    def predict(self, image, shape):
        _, peak, mass = self.options(image, shape)
        return peak if mass.any() else np.zeros(shape, bool)
