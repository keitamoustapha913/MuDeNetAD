"""Separate thick additions from touching components using healthy widths."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_recast as previous
from .shared_fragments import contrast


def distance(image, threshold):
    foreground = (contrast(image) > threshold).astype("B")
    closed = cv.morphologyEx(foreground, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    return cv.distanceTransform(closed, cv.DIST_L2, 5)


@dataclass
class Bulk:
    threshold: float
    typical: float
    radius: int
    peak: float

    @classmethod
    def learn(cls, material, images, valid):
        if material is None or not len(images) or not len(valid):
            return None
        parts = material.model.parts
        peaks = [distance(im, parts.threshold).max() for im in (*images, *valid)]
        radius = int(np.ceil(np.quantile(peaks, 0.95)))
        if (
            radius < 2
            or not np.isfinite(max(peaks))
            or max(peaks) >= min(images[0].shape[:2])
        ):
            return None
        return cls(parts.threshold, parts.typical, radius, max(peaks))

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "unrestricted", "local", "complete"), prior)
        if not prior.any():
            return result
        field = distance(image, self.threshold)
        if field.max() <= self.peak:
            return result
        _, labels = cv.connectedComponents((field >= self.radius).astype("B"))
        target = labels.flat[field.argmax()]
        if not target:
            return result
        y, x = np.where(labels == target)
        points = np.column_stack([x, y]).astype("i")
        core = cv.fillConvexPoly(np.zeros_like(labels, "B"), cv.convexHull(points), 1)
        side = 2 * self.radius - 1
        mask = (
            cv.dilate(core, cv.getStructuringElement(cv.MORPH_ELLIPSE, (side, side)))
            > 0
        )
        result["unrestricted"] = mask
        if prior.sum() <= 3 * self.typical and prior[y, x].mean() > 0.5:
            result["local"] = mask
            if mask.sum() > self.typical:
                result["complete"] = mask
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    bulk: Bulk | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Bulk.learn(base.material, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.bulk is None else self.bulk.options(image, prior)["complete"]
        )
