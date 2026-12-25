"""Find weak surplus parts after a complete learned inventory is accounted for."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def disk(shape, center, radius):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius**2


def segment(image, region, bright):
    values = cv.cvtColor(image, cv.COLOR_BGR2GRAY)[region]
    if len(values) < 2 or not np.ptp(values):
        return None
    threshold = cv.threshold(values, 0, 1, cv.THRESH_OTSU)[0]
    mask = np.zeros(region.shape, bool)
    mask[region] = (values > threshold) == bright
    return mask if mask.any() else None


@dataclass
class SpareComponent:
    floor: float
    ceiling: float
    bright: bool
    radius: float

    @classmethod
    def learn(cls, mobile, train, validation):
        def observe(images):
            scores = []
            contrast = []
            for image in images:
                peaks = mobile.locate(image)
                scores.append(peaks[-1, 2])
                gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                radius = mobile.radius
                half = round(2 * radius)
                y, x = np.ogrid[-half : half + 1, -half : half + 1]
                dist = np.hypot(x, y)
                for center in peaks[:-1, :2]:
                    view = cv.getRectSubPix(
                        gray, (2 * half + 1, 2 * half + 1), tuple(center)
                    )
                    contrast.append(
                        view[dist <= radius].mean() - view[dist > 1.5 * radius].mean()
                    )
            return max(scores), np.median(contrast)

        a, b = observe(train)
        c, d = observe(validation)
        floor = max(a, c)
        if b * d <= 0 or not np.isfinite(floor) or floor >= mobile.ceiling:
            return None
        return cls(
            float(floor), float(mobile.ceiling), bool(b > 0), float(mobile.radius)
        )

    def eligible(self, peaks):
        return peaks[-2, 2] >= self.ceiling and self.floor < peaks[-1, 2] < self.ceiling

    def predict(self, image, peaks):
        if not self.eligible(peaks):
            return None
        region = disk(image.shape[:2], peaks[-1, :2], self.radius)
        return segment(image, region, self.bright)
