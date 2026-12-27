"""Restrict a surface warning to novel colours inside an otherwise normal body."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from .axis_completion import Atlas
from .colour_support import code
from .remnant import largest
from .slot_surface import SlotSurface


def classify(surface, mask, low, high):
    if not mask.any():
        return False
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(surface | mask))
    index = labels[mask][0]
    return (
        surface[mask].mean() > 0.5
        and low <= stats[index, 4] <= high
        and (surface & (labels == index) & ~mask).any()
    )


@dataclass
class Tint:
    atlas: Atlas
    distance: np.ndarray
    low: int
    high: int
    limit: int

    @classmethod
    def learn(cls, train, val, seed):
        model = SlotSurface.learn(train, val, seed)
        if model is None:
            return None
        return cls.from_atlas(model.model.atlas, train, val)

    @classmethod
    def from_atlas(cls, atlas, train, val):
        observed = np.zeros((64,) * 3, bool)
        for im in train:
            observed[code(im)] = True
        areas = [p.area for im in val for p in atlas.candidates(im)]
        model = cls(atlas, distance_transform_edt(~observed), min(areas), max(areas), 0)
        model.limit = max(int(model.novel(im).sum()) for im in val)
        return model

    def novel(self, im):
        mask = self.distance[code(im)] > 1.5
        return largest(
            cv.morphologyEx(np.uint8(mask), cv.MORPH_CLOSE, np.ones((7, 7), "B")) > 0
        )

    def options(self, im):
        mask = self.novel(im)
        if mask.sum() <= max(25, 2 * self.limit):
            return {}
        out = {"unrestricted": mask}
        parts = self.atlas.candidates(im)
        intact = len(parts) == self.atlas.count and all(
            p.area >= self.low for p in parts
        )
        if intact and classify(self.atlas.foreground(im), mask, self.low, self.high):
            out["internal"] = mask
        return out

    def predict(self, im, prior):
        if not prior.any():
            return prior
        mask = self.options(im).get("internal")
        return mask if mask is not None and prior.sum() > mask.sum() else prior
