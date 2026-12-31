"""Refine a whole-region warning when its material is still visible."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import material_extent, material_regions, texture_spread
from .area_landmarks import thumbnail


def coverage_floor(coverage):
    """Use the lower Tukey fence for the fraction of material still present."""
    q1, q3 = np.percentile(coverage, [25, 75])
    return max(0.5, float(q1 - 1.5 * (q3 - q1)))


@dataclass
class Footprint:
    part: np.ndarray
    field: object
    floor: float

    def refine(self, image):
        visible = (self.field(image) > 0.5) & self.part
        if visible.sum() >= self.floor * self.part.sum():
            return visible
        return self.part


@dataclass
class MixtureFootprints:
    models: list

    @classmethod
    def fit(cls, train, valid, seed):
        if min(len(train), len(valid)) < 5:
            return None
        features = np.stack([material_regions.features(thumbnail(im)) for im in train])
        labels = material_regions.discover(features)
        if labels is None:
            return None
        shared = {j for pair in texture_spread.adjacent(labels) for j in pair}
        regions = cv.resize(
            labels.astype("B"), train[0].shape[1::-1], interpolation=cv.INTER_NEAREST
        )
        models = []
        sample = train[:: max(2, len(train) // 70)]
        for j in sorted(shared):
            part = regions == j
            field = material_extent.train(sample, part, seed, narrow=True)
            if field is None:
                continue
            coverage = [(field(im)[part] > 0.5).mean() for im in valid]
            models.append(Footprint(part, field, coverage_floor(coverage)))
        return cls(models) if models else None

    def predict(self, image, prior):
        for model in self.models:
            if np.array_equal(prior, model.part):
                return model.refine(image)
        return prior
