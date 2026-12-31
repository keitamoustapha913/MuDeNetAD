"""Refine unusual local appearances using spatial statistics of healthy images."""

import cv2 as cv
import numpy as np


def features(image):
    x = (
        cv.resize(image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype(
            "f"
        )
        / 255
    )
    gray = x.mean(2)
    texture = cv.blur(abs(gray - cv.blur(gray, (3, 3))), (3, 3))
    return np.dstack(
        [x, x / (gray[..., None] + 0.1), x - cv.GaussianBlur(x, (0, 0), 3), texture]
    )


def calibrate(fields):
    """Hold each validation image out of its own local maximum."""
    nearby = np.stack([cv.dilate(z, np.ones((5, 5), "uint8")) for z in fields])
    second, first = np.partition(nearby, -2, axis=0)[-2:]
    floor = 20.0
    ratios = fields / (floor + np.where(nearby == first, second, first))
    return floor + first, 2 * np.quantile(ratios.max((1, 2)), 0.95)


def outline(field, scale, limit, shape):
    ratio = field / scale
    peak = np.unravel_index(ratio.argmax(), ratio.shape)
    if ratio[peak] <= limit:
        return np.zeros(shape, bool)
    support = field > field[peak] * 0.2
    _, labels = cv.connectedComponents(support.astype("uint8"))
    region = np.where(labels == labels[peak], field, 0)
    return cv.resize(region, shape[::-1]) > field[peak] * 0.2


class LocalOutline:
    def __init__(self, train, valid):
        x = np.stack([features(im) for im in train])
        self.mean = x.mean(0)
        x -= self.mean
        cov = np.einsum("nhwc,nhwd->hwcd", x, x) / len(x)
        self.inv = np.linalg.inv(
            cov.astype(float) + np.eye(x.shape[-1]) * 0.0001
        ).astype("f")
        self.scale, self.limit = calibrate(np.stack([self.field(im) for im in valid]))

    def field(self, image):
        d = features(image) - self.mean
        return cv.GaussianBlur(
            np.einsum("hwc,hwcd,hwd->hw", d, self.inv, d), (3, 3), 0.75
        )

    def predict(self, image):
        return outline(self.field(image), self.scale, self.limit, image.shape[:2])
