"""Refine whole-enclosure inventory warnings using observed free space."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .motif_space import gray
from .shared_enclosure import discover, roaming
from .shared_split_pairs import Inspector as Previous
from .site_enclosure import frame


def coordinates(image):
    geometry = frame(image)
    if geometry is None:
        return None
    origin, axes, size = geometry
    return np.vstack([origin, origin + axes * size[:, None]]).astype("f")


def silhouette(g):
    border = np.r_[g[0], g[-1], g[:, 0], g[:, -1]]
    median = np.median(border)
    cut = median + 6 * np.median(abs(border.astype("f") - median))
    mask = (cv.blur(g, (5, 5)) > cut).astype("B")
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    out = np.zeros_like(mask)
    if contours:
        cv.drawContours(out, [max(contours, key=cv.contourArea)], -1, 1, -1)
    return out > 0


@dataclass
class Review:
    area: np.ndarray
    hull: np.ndarray
    rectangle: np.ndarray
    source: np.ndarray
    reference: np.ndarray
    cut: float
    width: int

    @classmethod
    def learn(cls, images, valid, seed):
        train = images[:96]
        moving = roaming.Moving.learn(train, valid, seed)
        region = discover(moving, train, valid)
        if region is None or not region.any():
            return None
        frames = [c for im in train if (c := coordinates(im)) is not None]
        if len(frames) < len(train) / 2:
            return None
        source = np.median(frames, axis=0)
        if abs(np.linalg.det(source[1:] - source[0])) < 1:
            return None
        size = train[0].shape[1::-1]
        area, hull = [
            cv.resize(m.astype("B"), size, interpolation=cv.INTER_NEAREST) > 0
            for m in (region, moving.area)
        ]
        rect = cv.minAreaRect(cv.findNonZero(area.astype("B")))
        rectangle = cv.fillConvexPoly(
            np.zeros_like(area, "B"), np.rint(cv.boxPoints(rect)).astype("i"), 1
        )
        reference = cv.resize(
            np.median(list(map(roaming.thumb, train)), axis=0).astype("B"), size
        )
        samples = np.concatenate(
            [cv.subtract(gray(im), reference)[area] for im in train]
        )
        cut = cv.threshold(samples, 0, 255, cv.THRESH_OTSU)[0]
        return cls(area, hull, rectangle, source, reference, cut, len(moving.template))

    def occupied(self, g):
        bright = (cv.subtract(g, self.reference) > self.cut) & self.area
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (self.width, self.width))
        closed = cv.morphologyEx(bright.astype("B"), cv.MORPH_CLOSE, kernel)
        contours = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        return cv.drawContours(np.zeros_like(closed), contours, -1, 1, -1) > 0

    def options(self, image, prior):
        same = dict.fromkeys(("prior", "region", "occupied", "frame", "joint"), prior)
        if not (np.array_equal(prior, self.area) or np.array_equal(prior, self.hull)):
            return same
        dst = coordinates(image)
        if dst is None:
            return same
        g = gray(image)
        projected = cv.warpAffine(
            self.rectangle,
            cv.getAffineTransform(self.source, dst),
            g.shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        inside = (projected > 0) & silhouette(g)
        occupied = self.occupied(g)
        free = inside & ~occupied
        if not free.any():
            return same
        return {
            "prior": prior,
            "region": self.area,
            "occupied": self.area & ~occupied,
            "frame": inside,
            "joint": free,
        }


@dataclass
class Inspector:
    base: Previous
    review: Review | None

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        return cls(
            Previous.learn(sources, images, valid, seed, extra=extra),
            Review.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.review is None else self.review.options(image, prior)["joint"]
        )
