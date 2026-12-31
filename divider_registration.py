"""Estimate camera translation from recurring one-dimensional healthy signatures."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def signatures(image):
    gray = image.min(2).astype("f")
    return tuple(gray.mean(i) for i in (0, 1))


def offset(profile, reference):
    width = len(reference)
    if len(profile) != width:
        raise ValueError("Expected the same field of view")
    # Treat uncovered pixels as neutral after centering. The full correlation
    # retains the overlap penalty, unlike a comparison of tiny edge fragments.
    corr = np.correlate(
        profile - profile.mean(), reference - reference.mean(), mode="full"
    )
    if not corr.max() > 0:
        return 0
    return int(corr.argmax()) - width + 1


def translate(image, shift):
    x, y = shift
    return cv.warpAffine(
        image,
        np.float32([[1, 0, x], [0, 1, y]]),
        image.shape[1::-1],
        flags=cv.INTER_NEAREST,
    )


@dataclass
class Registration:
    reference: tuple
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def fit(cls, train):
        profiles = list(map(signatures, train))
        ref = tuple(
            np.mean(collection, axis=0) for collection in zip(*profiles, strict=True)
        )
        shifts = np.array(
            [
                [offset(p, r) for p, r in zip(view, ref, strict=True)]
                for view in profiles
            ]
        )
        return cls(ref, shifts.min(0), shifts.max(0))

    def estimate(self, image):
        return np.array(
            [
                offset(p, r)
                for p, r in zip(signatures(image), self.reference, strict=True)
            ]
        )

    def predict(self, detector, image, *, always=False):
        shift = self.estimate(image)
        if not always and np.all((shift >= self.low) & (shift <= self.high)):
            return detector.predict(image)
        aligned = translate(image, -shift)
        return translate(np.uint8(detector.predict(aligned)), shift) > 0
