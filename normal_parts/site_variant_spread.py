"""Look for a learned material where no healthy product showed it."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .data import pose, translate
from .site_fill import fit, infer


def solid_region(mask):
    """Ignore thin registration errors and bridge holes inside the strongest region."""
    binary = mask.astype("B")
    core = cv.erode(binary, np.ones((3, 3), "B"), borderValue=0)
    if not core.any():
        return np.zeros_like(mask)
    _, labels = cv.connectedComponents(binary)
    winner = np.bincount(labels[core > 0]).argmax()
    hull = cv.convexHull(cv.findNonZero(np.uint8(labels == winner)))
    return cv.fillConvexPoly(np.zeros(binary.shape, "B"), hull, 1) > 0


def reduce_image(image):
    return cv.resize(image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)


def nearest(images, references):
    return np.abs(images[:, None] - references).mean((2, 3)).argmin(1)


@dataclass
class VariantSpread:
    net: object
    template: np.ndarray
    support: np.ndarray
    references: np.ndarray
    seen: np.ndarray
    limit: int

    @classmethod
    def learn(cls, detector, train, validation, seed):
        if len(detector.avg) < 2 or not len(validation):
            return None
        means = np.stack([reduce_image(im) for im in detector.avg])
        variation = means.std(0).mean(-1)
        support = variation > variation.max() * 0.45
        if not support.any() or not (variation < variation.max() * 0.2).any():
            return None
        references = means[:, support]
        template = detector.template
        images = np.stack(
            [reduce_image(translate(im, pose(im, template))) for im in train]
        )
        labels = nearest(images[:, support], references)
        if len(np.unique(labels)) != len(means):
            return None
        net = fit(images, labels, variation, seed)
        seen = np.zeros_like(support)
        for k, prob in zip(labels, infer(net, images), strict=True):
            seen |= prob[..., k] > 0.5
        model = cls(net, template, support, references, seen, 0)
        model.limit = max(int(model.candidate(im)[0].sum()) for im in validation)
        return model

    def candidate(self, image):
        shift = pose(image, self.template)
        small = reduce_image(translate(image, shift))
        k = nearest(small[self.support][None], self.references)[0]
        material = infer(self.net, small[None])[0, ..., k] > 0.5
        return solid_region(material & ~self.seen), shift

    def predict(self, image, prior):
        if prior.any():
            return prior
        mask, shift = self.candidate(image)
        if mask.sum() <= self.limit:
            return prior
        full = cv.resize(
            mask.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
        )
        return translate(full, -np.asarray(shift)) > 0
