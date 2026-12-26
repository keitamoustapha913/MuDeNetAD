"""Ask whether a linked patch is itself unfamiliar before blaming its pairing."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .context_views import collect, observe


def deviations(examples, query):
    """Match against actual normal examples, allowing small exposure shifts."""
    errors = examples.astype("f") - query
    errors -= np.median(errors, axis=(1, 2), keepdims=True)
    distances = np.abs(errors).mean(3)
    best = np.argsort(np.minimum(distances, 40).mean((1, 2)))[:5]
    return cv.blur(np.median(distances[best], axis=0), (3, 3))


def project(mask, point, radius, shape):
    x, y = np.rint(point).astype(int)
    out = np.zeros(shape, bool)
    roi = out[max(0, y - radius) : y + radius, max(0, x - radius) : x + radius]
    roi[:] = (
        cv.resize(np.uint8(mask), roi.shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    )
    return out


@dataclass
class PairedNovelty:
    difference = staticmethod(deviations)
    composition: object
    patches: dict
    limits: dict

    @staticmethod
    def prepare(examples, seed):
        return examples

    @classmethod
    def learn(cls, composition, train, val, seed=42):
        code = composition.model.scan.code
        points = np.stack(
            [np.column_stack(composition.detector.locate(im))[:-1, :2] for im in train]
        )
        views, _ = collect(train, points, code.centers, code.radius)
        model = cls(
            composition, {j: cls.prepare(views[:, j], seed) for j in code.networks}, {}
        )
        for im in val:
            for j, _, field, _ in model.fields(im):
                model.limits[str(j)] = max(
                    model.limits.get(str(j), 0.0), float(field.max())
                )
        return model

    def fields(self, image):
        code = self.composition.model.scan.code
        row = np.column_stack(self.composition.detector.locate(image))
        points = row[:-1, :2]
        aligned = points[linear_sum_assignment(cdist(code.centers, points))[1]]
        views, _ = observe(image, aligned, code.radius)
        conflicts = code.conflicts(image, row)
        for j, examples in self.patches.items():
            yield j, aligned[j], self.difference(examples, views[j]), j in conflicts

    @staticmethod
    def regions(field, limit):
        if field.max() <= limit:
            return {}
        return {fraction: field > fraction * limit for fraction in (0.5, 1.0)}

    def masks(self, image):
        radius = self.composition.model.scan.code.radius
        result = {}
        for j, point, field, conflict in self.fields(image):
            limit = self.limits[str(j)]
            for fraction, region in self.regions(field, limit).items():
                mask = project(region, point, radius, image.shape[:2])
                for name in ["any", "conflict"] if conflict else ["any"]:
                    key = f"{name}_{fraction}"
                    result[key] = result.get(key, False) | mask
        return result
