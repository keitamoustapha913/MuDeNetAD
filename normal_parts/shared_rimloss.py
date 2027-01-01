"""Find exposed backdrop inside a footprint learned from intact photos."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_outsize as previous


def corners(image):
    h, w = image.shape[:2]
    k = max(1, min(h, w) // 40)
    pixels = np.vstack(
        [image[:k, :k], image[:k, -k:], image[-k:, :k], image[-k:, -k:]]
    ).reshape(-1, 3)
    center = np.median(pixels, 0)
    spread = np.linalg.norm(pixels - center, axis=1) / np.sqrt(3)
    return center, np.percentile(spread, 99)


def background(image, center, radius):
    diff = cv.absdiff(image, tuple(center) + (0.0,))
    return cv.blur(cv.cvtColor(diff, cv.COLOR_BGR2GRAY), (3, 3)) <= radius


def distance(mask):
    return cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5)


@dataclass
class Footprint:
    center: np.ndarray
    radius: int
    depth: np.ndarray
    limit: float

    @classmethod
    def learn(cls, images, valid):
        centers, spreads = zip(*(corners(im) for im in images))
        center = np.median(centers, axis=0)
        spread = np.median(spreads)
        if spread > 20:
            return None
        radius = max(3, round(spread))
        inside = ~np.any([background(im, center, radius) for im in images], axis=0)
        if not inside.any() or inside.all():
            return None
        limit = max(
            3.0,
            max(
                distance(background(im, center, radius) & inside).max() for im in valid
            ),
        )
        return cls(center, radius, distance(inside), float(limit))

    def options(self, image):
        exposed = background(image, self.center, self.radius) & (self.depth > 0)
        thickness = distance(exposed)
        core = (thickness > self.limit) & (
            (self.depth > 3 * self.limit) | (thickness > 2 * self.limit)
        )
        if not core.any():
            return core, core.copy()
        _, labels = cv.connectedComponents(exposed.astype(np.uint8))
        patch = np.isin(labels, np.unique(labels[core]))
        # Include the transition between the exposed background and intact material.
        r = round(self.limit)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        expanded = cv.dilate(patch.astype(np.uint8), kernel) > 0
        return patch, expanded & (self.depth > 0)

    def predict(self, image):
        return self.options(image)[1]


@dataclass
class Inspector:
    base: previous.Inspector
    footprint: Footprint | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Footprint.learn(images, valid),
        )

    def predict(self, image):
        mask = self.base.predict(image)
        if self.footprint is not None:
            mask |= self.footprint.predict(image)
        return mask
