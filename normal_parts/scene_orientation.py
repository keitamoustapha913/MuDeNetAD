"""Match a camera quarter turn to the spatial appearance of healthy photos."""

from dataclasses import dataclass

import numpy as np

from .mark_frame import rotate, thumbnail


def directions(shape, observed):
    h, w = observed
    if (h, w) == shape:
        return (0, 1, 2, 3) if h == w else (0, 2)
    if (w, h) == shape:
        return (1, 3)
    raise ValueError("Unexpected camera dimensions")


@dataclass
class SceneOrientation:
    shape: tuple[int, int]
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train):
        if len(train) < 2:
            return None
        shape = train[0].shape[:2]
        x = np.stack([thumbnail(im) for im in train]).astype("f")
        return cls(shape, x.mean(0), x.std(0, ddof=1).clip(1))

    def cost(self, views):
        # Estimate a single exposure change separately for each proposed orientation.
        ratios = views / self.mean.clip(1)
        gain = np.median(ratios, axis=(-3, -2, -1), keepdims=True).clip(0.1)
        residual = (views / gain - self.mean) / self.scale
        return np.log1p(residual**2).mean(axis=(-3, -2, -1))

    def align(self, image):
        choices = directions(self.shape, image.shape[:2])
        view = thumbnail(image)
        views = np.stack([np.rot90(view, k) for k in choices]).astype("f")
        turns = choices[int(self.cost(views).argmin())]
        return rotate(image, turns), turns
