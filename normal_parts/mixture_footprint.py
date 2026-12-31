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


def interior_cutoff(scores):
    """Halfway in log odds from the decision boundary to healthy interiors."""
    if not scores:
        return 0.5
    mean = float(np.mean(scores))
    if not 0.5 < mean < 1:
        return 0.5
    return float(np.sqrt(mean) / (np.sqrt(mean) + np.sqrt(1 - mean)))


@dataclass
class Footprint:
    part: np.ndarray
    field: object
    floor: float
    shared: tuple[object, float] | None = None
    cutoff: float = 0.5

    def refine(self, image):
        scores = self.field(image)
        visible = (scores > 0.5) & self.part
        if visible.sum() >= self.floor * self.part.sum():
            confident = (scores > self.cutoff) & self.part
            return confident if confident.any() else visible
        if self.shared is not None:
            field, floor = self.shared
            occupied = (field(image) > 0.5) & self.part
            if occupied.sum() >= floor * self.part.sum():
                return occupied
        return self.part


@dataclass
class MixtureFootprints:
    models: list

    @classmethod
    def fit(cls, train, valid, seed, *, shared_coverage=True, interior_confidence=True):
        if min(len(train), len(valid)) < 5:
            return None
        features = np.stack([material_regions.features(thumbnail(im)) for im in train])
        labels = material_regions.discover(features)
        if labels is None:
            return None
        pairs = texture_spread.adjacent(labels)
        shared = {j for pair in pairs for j in pair}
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
            core = material_extent.distance(part) > 16
            coverage, confidence = [], []
            for im in valid:
                scores = field(im)
                coverage.append((scores[part] > 0.5).mean())
                if interior_confidence and core.any():
                    confidence.append(scores[core].mean())
            models.append(
                Footprint(
                    part,
                    field,
                    coverage_floor(coverage),
                    cutoff=interior_cutoff(confidence),
                )
            )
        if shared_coverage and models:
            # Fit one foreground field per connected group of adjacent materials.
            groups = {j: {j} for j in shared}
            for a, b in pairs:
                joined = groups[a] | groups[b]
                for j in joined:
                    groups[j] = joined
            for ids in sorted({tuple(sorted(group)) for group in groups.values()}):
                union = np.isin(regions, ids)
                members = [model for model in models if (model.part & union).any()]
                if len(members) < 2:
                    continue
                pooled = material_extent.train(sample, union, seed, narrow=True)
                if pooled is None:
                    continue
                fractions = np.stack(
                    [
                        [mask[member.part].mean() for member in members]
                        for im in valid
                        for mask in [pooled(im) > 0.5]
                    ]
                )
                for member, values in zip(members, fractions.T, strict=True):
                    member.shared = (pooled, coverage_floor(values))
        return cls(models) if models else None

    def predict(self, image, prior):
        for model in self.models:
            if np.array_equal(prior, model.part):
                return model.refine(image)
        return prior
