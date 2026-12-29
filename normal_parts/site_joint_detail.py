"""Look for agreement between fine changes and unusual local texture combinations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

STRIDE = 3
WINDOW = 5


def features(tile):
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY).astype("f")
    planes = [gray]
    for sigma in (1, 2, 4):
        blurred = cv.GaussianBlur(gray, (0, 0), sigma)
        planes.extend(
            [
                blurred,
                abs(gray - blurred),
                cv.Sobel(blurred, cv.CV_32F, 1, 0),
                cv.Sobel(blurred, cv.CV_32F, 0, 1),
            ]
        )
    return cv.blur(np.dstack(planes), (WINDOW, WINDOW))[1::STRIDE, 1::STRIDE]


def agreement(relative, neural):
    # Allow separated neural responses within the same unusual surface region.
    n, labels = cv.connectedComponents((relative > 0.8).astype(np.uint8))
    strong = (relative > 1) & (neural > 1.5)
    counts = np.bincount(labels[strong], minlength=n)
    return counts[labels] >= (WINDOW * STRIDE) ** 2


@dataclass
class JointDetail:
    center: np.ndarray
    precision: np.ndarray
    limit: float

    @classmethod
    def learn(cls, training, validation):
        x = np.stack([features(tile) for tile in training])
        center = x.mean(0)
        delta = x - center
        cov = np.einsum("nhwi,nhwj->hwij", delta, delta, optimize=True) / len(x)
        # Stabilize flat regions and correlated filter channels.
        cov += np.diag(x.var(0).mean((0, 1)) * 0.01 + 1e-4)
        self = cls(center, np.linalg.inv(cov), 0.0)
        self.limit = max(float(self.distance(tile).max()) for tile in validation)
        return self

    def distance(self, tile):
        delta = features(tile) - self.center
        squared = np.einsum(
            "hwi,hwij,hwj->hw", delta, self.precision, delta, optimize=True
        )
        return cv.blur(np.sqrt(np.maximum(0, squared)), (WINDOW, WINDOW))

    def predict(self, tile, neural):
        if self.limit <= 0:
            return np.zeros_like(neural, dtype=bool)
        relative = cv.resize(self.distance(tile), neural.shape[::-1]) / self.limit
        return agreement(relative, neural)
