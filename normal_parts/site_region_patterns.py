"""Look for missing local appearances inside a learned material region."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_presence
from .site_material_codes import patches


def color(image):
    return patches(image)[:, :, :3] * 255


def score(low, observed):
    """Require a decline in both average amount and peak local concentration."""
    ratio = np.where(low > 1e-4, low / observed.clip(1e-6), 0)
    return float(ratio[[0, 3]].min(0).max())


@dataclass
class Patterns:
    models: list
    minimum: np.ndarray

    @classmethod
    def learn(cls, parts, train, validation, seed):
        data = np.stack([color(im) for im in train])
        val = np.stack([color(im) for im in validation])
        models, minimum = [], []
        for mask, _ in parts:
            net = site_presence.fit(site_presence.samples(data, mask), seed)
            normal = site_presence.measure(net, data, mask)
            held = site_presence.measure(net, val, mask)
            models.append((mask, net))
            minimum.append(np.minimum(normal.min(0), held.min(0)))
        return cls(models, np.stack(minimum))

    def predict(self, image, prior):
        if prior.any():
            return prior
        x = color(image)[None]
        scores = [
            score(low, site_presence.measure(net, x, mask)[0])
            for (mask, net), low in zip(self.models, self.minimum, strict=True)
        ]
        if max(scores) <= 2:
            return prior
        mask = self.models[np.argmax(scores)][0]
        return (
            cv.resize(
                mask.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
