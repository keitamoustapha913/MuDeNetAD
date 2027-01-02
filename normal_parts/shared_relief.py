"""Learn local shading disruptions on recurrent items from intact surfaces."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_contact_path as previous
from .shared_surface_swap import Swap


def pit(image, _donor, rng):
    """Preserve the original texture under a light or dark patch with a shaded rim."""
    h, w = image.shape[:2]
    y, x = rng.integers(8, h - 8), rng.integers(8, w - 8)
    a, b = rng.uniform(3, 14), rng.uniform(1.5, 8)
    theta = rng.uniform(0, np.pi)
    dy, dx = np.ogrid[-y : h - y, -x : w - x]
    radius = ((dx * np.cos(theta) + dy * np.sin(theta)) / a) ** 2 + (
        (dy * np.cos(theta) - dx * np.sin(theta)) / b
    ) ** 2
    field = cv.resize(rng.standard_normal((24, 24)).astype("f"), (w, h))
    patch = radius < 1 + 0.22 * field
    patch[y, x] = True
    alpha = cv.GaussianBlur(patch.astype("f"), (0, 0), rng.uniform(0.4, 1.1))
    rim = cv.Sobel(alpha, cv.CV_32F, 0, 1) * rng.uniform(-12, 12)
    strength = rng.choice([-1, 1]) * rng.uniform(16, 85)
    depth = alpha * (strength + field * rng.uniform(0, 15)) + rim
    return np.clip(
        image + depth[..., None] + alpha[..., None] * rng.normal(0, 8, 3), 0, 255
    ).astype("B"), patch


def learn(images, valid, seed):
    return Swap.learn(images, valid, seed, edit=pit, steps=650)


@dataclass
class Inspector:
    base: previous.Inspector
    surface: Swap | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        if self.surface is None or prior.any():
            return prior
        return self.surface.options(image, prior)["relative"]
