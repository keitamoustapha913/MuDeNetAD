"""Validate a proposed moving inventory by learned count and type consistency."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import mobile_counts as mobile


@dataclass(frozen=True)
class View:
    spec: tuple
    reference: float | None = None

    def correct(self, gray):
        if self.reference is None:
            return gray
        gain = self.reference / max(np.median(gray), 1)
        return np.clip(np.rint(gray * gain), 0, 255).astype("B")

    def transform(self, gray):
        gray = self.correct(gray)
        scale = 6 / self.spec[3]
        return gray if scale == 1 else cv.resize(gray, None, fx=scale, fy=scale)

    def resize(self, image):
        return self.transform(mobile.gray_image(image))


def choose(images, spec):
    """Compare the original proposal with exposure correction at native resolution."""
    if len(spec) == 1:
        return None
    original = View(spec)
    # The compact classifier expects radius six. Native sampling is a
    # candidate only when it falls within the discovered size band.
    if not spec[3] * 0.7 <= 6 < spec[3] * 1.3:
        return original
    reference = float(np.median(np.median(images, axis=(1, 2))))
    if reference <= 0:
        return original
    view = View(spec, reference)
    corrected = [view.correct(im) for im in images]
    best = original
    for level in range(20, 241, 10):
        candidate = (*spec[:2], level, 6.0, *spec[4:])
        score = float(
            np.mean(
                [len(mobile.candidates(im, candidate)) == spec[4] for im in corrected]
            )
        )
        if score > best.spec[0]:
            best = View((score, *candidate[1:]), reference)
    return best


def calibrate(images, held, view, seed):
    spec = (*view.spec[:3], 6.0, *view.spec[4:])
    cal = mobile.calibrate(images, held, spec, seed)
    if cal is None:
        return None
    # The detector must separate the weakest expected peak from the
    # strongest extra peak on independent healthy photos as well.
    peaks = mobile.scan(cal[0], held, 6)[:, :, 2]
    k = spec[4]
    limit = cal[2]["threshold"]
    if not np.quantile(peaks[:, k], 0.95) < limit < np.quantile(peaks[:, k - 1], 0.05):
        return None
    return cal
