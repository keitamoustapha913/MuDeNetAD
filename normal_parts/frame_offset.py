"""Estimate camera motion with a correlation filter fitted on normal images."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def spectrum(image):
    h, w = image.shape[:2]
    small = cv.resize(image, (w // 4, h // 4), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype("f")
    x = cv.Sobel(gray, -1, 1, 0)
    y = cv.Sobel(gray, -1, 0, 1)
    return np.fft.rfft2(
        np.stack([gray - cv.blur(gray, (13, 13)), x, y, np.hypot(x, y)])
    )


@dataclass
class FrameOffset:
    kernel: np.ndarray
    shape: tuple

    @classmethod
    def learn(cls, images):
        if not len(images) or min(images[0].shape[:2]) < 16:
            raise ValueError("Expected normal images at least 16 pixels wide and high")
        total = power = 0
        for image in images:
            z = spectrum(image)
            total = total + z
            power = power + abs(z) ** 2
        # Each channel learns a ridge-regularized filter with a unit impulse
        # at the normal origin as the target response.
        regularizer = max(float(power.mean()) * 0.01, 1e-8)
        return cls(total.conj() / (power + regularizer), images[0].shape[:2])

    def response(self, image):
        if image.shape[:2] != self.shape:
            raise ValueError("Camera and training images must have the same size")
        response = np.fft.irfft2(
            (self.kernel * spectrum(image)).sum(0), s=tuple(np.array(self.shape) // 4)
        )
        return cv.GaussianBlur(response, (5, 5), 0.8)

    def estimate(self, image):
        response = self.response(image)
        y, x = np.unravel_index(response.argmax(), response.shape)
        h, w = response.shape
        return np.array([x if x < w / 2 else x - w, y if y < h / 2 else y - h]) * 4


def coverage(shape, center, footprint, coords):
    """Fraction of the two-pixel footprint grid visible in the frame."""
    positions = coords[footprint] + center
    return float(((positions >= 0) & (positions < shape[::-1])).all(1).mean())
