"""Estimate translation and exposure from a healthy collection, without part coordinates."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .data import translate
from .grid_context import describe


def view(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return cv.resize(gray, (160, 128), interpolation=cv.INTER_AREA).astype("f")


def motion(gray, template):
    pad = 12
    match = cv.matchTemplate(gray, template[pad:-pad, pad:-pad], cv.TM_CCOEFF_NORMED)
    if np.ptp(match) < 1e-6:
        return np.zeros(2, dtype=int)
    y, x = np.unravel_index(match.argmax(), match.shape)
    return np.array([pad - x, pad - y])


@dataclass
class Fixture:
    template: np.ndarray

    @classmethod
    def learn(cls, train):
        stack = np.stack([view(im) for im in train])
        template = np.median(stack, 0)
        for _ in range(2):
            template = np.median(
                np.stack([translate(g, motion(g, template)) for g in stack]), 0
            )
        return cls(template)

    def transform(self, im):
        shift = motion(view(im), self.template)
        shift = np.rint(
            shift * np.array(im.shape[1::-1]) / np.array(self.template.shape[::-1])
        ).astype(int)
        aligned = translate(im, shift)
        bias = np.median(view(aligned) - self.template)
        g = describe(aligned)
        corrected = g.copy()
        corrected[..., :3] -= bias
        return [describe(im), g, corrected], shift


def coverage(truth, shift):
    # Translate annotations with no reflected copies and keep the original denominator.
    h, w = truth.shape
    return cv.warpAffine(
        truth.astype("f"), np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (w, h)
    )


def recover(model, im):
    # Inject known nuisance variation into a healthy view.
    altered = translate(im, (12, -8)).astype("f") + 10
    altered = altered.clip(0, 255).astype("B")
    grids, _ = model.transform(im)
    other, _ = model.transform(altered)
    return np.abs(np.stack(grids) - np.stack(other)).mean((1, 2, 3))
