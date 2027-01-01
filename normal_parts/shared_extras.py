"""Estimate a normal part silhouette and locate excess members of a learned group."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_roaming as roaming
from . import shared_subtypes as sub


def native(image, centers, size):
    step = np.array(image.shape[1::-1]) / np.array(roaming.thumb(image).shape[::-1])
    points = (centers[:, ::-1] + 0.5) * step - 0.5
    width, height = np.maximum(1, np.rint(step * size).astype(int))
    return points, (int(width), int(height))


def silhouette(patches):
    median = np.median(patches, axis=0).astype("B")
    border = np.concatenate([median[0], median[-1], median[:, 0], median[:, -1]])
    deviation = np.abs(median.astype("f") - np.median(border)).astype("B")
    _, mask = cv.threshold(deviation, 0, 1, cv.THRESH_OTSU)
    return median, mask.astype(bool)


def place(gray, point, reference, mask, margin):
    """Refine the low-resolution center by matching the full resolution reference."""
    h, w = reference.shape
    x, y = np.rint(point - [(w - 1) / 2, (h - 1) / 2]).astype(int)
    left, top = max(0, x - margin), max(0, y - margin)
    crop = gray[top : y + h + margin, left : x + w + margin]
    out = np.zeros(gray.shape, bool)
    if crop.shape[0] < h or crop.shape[1] < w:
        return out
    u, v = cv.minMaxLoc(cv.matchTemplate(crop, reference, cv.TM_CCOEFF_NORMED))[3]
    out[top + v : top + v + h, left + u : left + u + w] = mask
    return out


def surplus(labels, expected):
    counts = np.bincount(labels, minlength=len(expected))
    return (counts > expected)[labels]


@dataclass
class Extras:
    types: sub.Subtypes
    references: list

    @classmethod
    def learn(cls, types, train):
        if types is None or not len(train):
            return None
        moving = types.moving
        size = len(moving.template)
        _, centers = roaming.dense(
            moving.net, list(map(roaming.thumb, train)), moving.template
        )
        groups = [[], []]
        for im, c in zip(train, centers[:, : moving.count], strict=True):
            features, _ = sub.profiles(im, c, size)
            labels = sub.probs(types.classifier, features).argmax(-1)
            points, shape = native(im, c, size)
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            for label, point in zip(labels, points, strict=True):
                groups[label].append(cv.getRectSubPix(gray, shape, tuple(point)))
        if not all(groups):
            return None
        return cls(types, [silhouette(group) for group in groups])

    def options(self, image):
        types = self.types
        moving = types.moving
        scores, centers = roaming.dense(
            moving.net, [roaming.thumb(image)], moving.template
        )
        empty = np.zeros(image.shape[:2], bool)
        n = moving.count
        if scores.shape[1] <= n or scores[0, n] <= types.extra:
            return (empty,) * 5
        count = max(n + 1, int((scores[0] > types.extra).sum()))
        c = centers[0, :count]
        size = len(moving.template)
        features, rays = sub.profiles(image, c, size)
        labels = sub.probs(types.classifier, features).argmax(-1)
        selected = surplus(labels, [n - types.expected, types.expected])
        points, shape = native(image, c, size)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        margin = max(1, round(max(shape) / size))
        masks = np.stack(
            [
                place(gray, point, *self.references[label], margin)
                for point, label in zip(points, labels, strict=True)
            ]
        )
        group = masks[selected].any(0)
        if sub.agreement(types.check, rays, labels) < types.vote_limit:
            return group, empty, empty, empty, empty
        coarse = np.stack(
            [
                place(gray, point, *self.references[label], 0)
                for point, label in zip(points, labels, strict=True)
            ]
        )
        return group, masks[n:].any(0), masks.any(0), coarse[selected].any(0), group

    def predict(self, image):
        return self.options(image)[-1]


@dataclass
class Inspector:
    base: sub.Inspector
    extras: Extras | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = sub.Inspector.learn(sources, images, valid, seed)
        return cls(base, Extras.learn(base.types, images))

    def predict(self, image):
        mask = self.base.predict(image)
        return mask if self.extras is None else mask | self.extras.predict(image)
