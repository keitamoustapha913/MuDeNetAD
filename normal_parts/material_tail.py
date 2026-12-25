"""Find an excess of unusual patches in a learned material subdivision."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def patches(image, width, mask):
    return cv.blur(image.astype("f"), (width, width))[::4, ::4][mask]


def excess(values, limits):
    """Integrate both tails independently so either end can trigger."""
    return np.stack(
        [np.maximum(limits[0] - values, 0), np.maximum(values - limits[1], 0)],
        axis=-1,
    )


@dataclass
class MaterialTail:
    region: np.ndarray
    inside: np.ndarray
    width: int
    axis: np.ndarray
    limits: np.ndarray
    ceiling: np.ndarray
    boundary: np.ndarray

    @classmethod
    def learn(cls, train, validation, region):
        if not len(train) or not len(validation) or not region.any():
            return None
        width = max(3, round(max(region.shape) / 8) | 1)
        inside = cv.distanceTransform(np.uint8(region), cv.DIST_L2, 5) > width / 8
        if inside.sum() < 2:
            return None
        x = np.stack([patches(im, width, inside) for im in train])
        # Principal direction of normal patch color, with a reproducible sign.
        variance, axes = np.linalg.eigh(np.cov(x.reshape(-1, 3).T))
        if variance[-1] <= 0:
            return None
        axis = axes[:, -1]
        if axis[np.argmax(abs(axis))] < 0:
            axis = -axis
        projected = x @ axis
        limits = np.quantile(projected, [0.001, 0.999])
        held = np.stack([patches(im, width, inside) @ axis for im in validation])
        normal = np.concatenate([projected, held])
        ceiling = excess(normal, limits).sum(1).max(0)
        pixels = np.stack([im[::4, ::4][inside] @ axis for im in train])
        boundary = np.quantile(pixels, [0.075, 0.925])
        return cls(region, inside, width, axis, limits, ceiling, boundary)

    def measure(self, image):
        values = patches(image, self.width, self.inside) @ self.axis
        return excess(values, self.limits)

    def predict(self, image):
        active = self.measure(image).sum(0) > self.ceiling
        if not active.any():
            return None
        field = cv.GaussianBlur(np.float32(image @ self.axis), (0, 0), 1)
        selected = (active[0] & (field < self.boundary[0])) | (
            active[1] & (field > self.boundary[1])
        )
        region = cv.resize(
            np.uint8(self.region), image.shape[1::-1], interpolation=cv.INTER_NEAREST
        )
        diameter = (self.width // 2) | 1
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (diameter, diameter))
        outline = cv.morphologyEx(region & selected, cv.MORPH_OPEN, kernel) > 0
        return outline if outline.any() else None

    def report(self):
        return {
            "area": int(self.region.sum()),
            "width": self.width,
            "axis": self.axis.tolist(),
            "limits": self.limits.tolist(),
            "ceiling": self.ceiling.tolist(),
            "boundary": self.boundary.tolist(),
        }
