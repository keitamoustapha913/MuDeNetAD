"""Require cumulative neural evidence for separated coarse composition masks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_atlas as at
from . import shared_tally as tally
from .shared_edge_depth import Inspector as Previous


def isolated(prior, coarse):
    """Only subtract an intact grid mask separated from all finer predictions."""
    if not coarse.any() or (coarse & ~prior).any():
        return False
    border = cv.dilate(coarse.astype("B"), np.ones((3, 3), "B")) > 0
    return not (border & prior & ~coarse).any()


def find_model(base):
    """Reuse the original transfer model when the inspector has one."""
    while base is not None:
        model = getattr(base, "prior", None)
        if isinstance(model, tally.Composition):
            return model
        base = getattr(base, "base", getattr(base, "previous", None))
    return None


def review(model, image, prior):
    if model is None or not prior.any() or prior.all():
        return prior
    z, d = model.fields(torch.from_numpy(at.patches(image))[None])
    if tally.mass(z).item() > model.mass_limit:
        return prior
    tiles = model.masks(z, d)[0].numpy()
    if not tiles.any():
        return prior
    coarse = tiles[at.index_map(prior.shape)]
    return prior & ~coarse if isolated(prior, coarse) else prior


@dataclass
class Inspector:
    base: Previous
    model: tally.Composition | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = Previous.learn(sources, images, valid, seed)
        return cls(base, find_model(base))

    def predict(self, image):
        return review(self.model, image, self.base.predict(image))
