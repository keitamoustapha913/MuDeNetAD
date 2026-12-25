"""Measure joint color and texture deviations inside learned material regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def describe(image, width):
    color = cv.cvtColor(image, cv.COLOR_BGR2YCrCb).astype("f")

    def shrink(x):
        return cv.resize(x, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)

    bands = [shrink(color)]
    for n in (3, 9, 25):
        detail = abs(color - cv.blur(color, (n, n)))
        bands.append(np.log(0.3 + shrink(detail)))
    x = np.dstack(bands)
    mean = cv.blur(x, (width, width))[::3, ::3]
    variance = cv.blur(x**2, (width, width))[::3, ::3] - mean * mean
    return np.concatenate([mean, np.log(0.01 + variance.clip(0))], 2)


@dataclass
class MaterialField:
    width: int
    center: np.ndarray
    scale: np.ndarray
    precision: np.ndarray
    inside: np.ndarray
    limit: float = 0.0

    @classmethod
    def learn(cls, images, validation, parts, *, diagonal=False):
        if not parts or min(images.shape[1:3]) < 48:
            return None
        width = max(3, round(max(images.shape[1:3]) / 40) | 1)
        mask = np.logical_or.reduce(parts)
        distance = cv.distanceTransform(np.uint8(mask), cv.DIST_L2, 5)
        rows = np.stack([describe(im, width) for im in images])
        h, w = rows.shape[1:3]
        inside = distance[::12, ::12][:h, :w] > 2 * width
        if not inside.any():
            return None
        center = rows.mean(0)
        std = rows.std(0)
        scale = std + np.median(std, axis=(0, 1)) * 0.25 + 1e-5
        z = (rows - center) / scale
        covariance = np.einsum("nhwi,nhwj->hwij", z, z) / len(z)
        identity = np.eye(z.shape[-1], dtype="f")
        if diagonal:
            covariance *= identity
        precision = np.linalg.inv(covariance + identity * 0.05)
        model = cls(width, center, scale, precision, inside)
        model.limit = max(float(model.response(im).max()) for im in validation)
        return model if model.limit > 0 else None

    def response(self, image):
        z = (describe(image, self.width) - self.center) / self.scale
        squared = np.einsum("...i,...ij,...j->...", z, self.precision, z)
        return cv.blur(np.sqrt(squared.clip(0)), (3, 3)) * self.inside

    def predict(self, image, *, seed=42, refine=True):
        scores = self.response(image)
        if scores.max() <= self.limit:
            return None
        # The map is sampled every third pixel on the quarter-size image.
        matrix = np.float32([[12, 0, 1.5], [0, 12, 1.5]])
        field = cv.warpAffine(scores, matrix, image.shape[1::-1])
        core = field > self.limit
        if not core.any():
            return None
        return expand(image, core, self.width * 4, seed) if refine else core


def expand(image, core, width, seed):
    """Keep the peak and let nearby pixels compete with the background."""
    distance = cv.distanceTransform(np.uint8(~core), cv.DIST_L2, 5)
    state = np.where(distance > width, cv.GC_BGD, cv.GC_PR_BGD).astype("uint8")
    state[core] = cv.GC_FGD
    if core.sum() < 5 or (state == cv.GC_BGD).sum() < 5:
        return core
    cv.setRNGSeed(int(seed) % (2**31))
    cv.grabCut(image, state, None, None, None, 1, cv.GC_INIT_WITH_MASK)
    return (state == cv.GC_FGD) | (state == cv.GC_PR_FGD)
