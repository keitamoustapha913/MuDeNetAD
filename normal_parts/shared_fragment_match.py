"""Measure changes against alternate appearances and nearby reference pixels."""

import cv2 as cv
import numpy as np

from .shared_fragment_extent import Inspector as BaseInspector
from .shared_fragment_extent import (
    Previous,
    R,
    Ranker,
    bank,
    describe,
    example,
    proposals,
)


def references(c, ref):
    d = np.abs(c[None, ::4, ::4].astype("f") - ref[:, ::4, ::4])
    err = (d * (R[None, ::4, ::4, None] > 14)).mean((1, 2, 3))
    return ref[np.argsort(err)[:5]].astype("f")


def nearest(c, near):
    return np.sqrt(np.min(np.sum(np.square(c[None] - near), axis=3), axis=0)) / 64


def nearby(c, typical):
    """Match the entire color vector at one location in the 3 by 3 neighborhood."""
    h, w = c.shape[:2]
    buf = cv.copyMakeBorder(typical, 1, 1, 1, 1, cv.BORDER_REPLICATE)
    dist = np.full((h, w), np.inf, "f")
    for i in range(3):
        for j in range(3):
            diff = c - buf[i : i + h, j : j + w]
            delta = cv.transform(diff * diff, np.ones((1, 3), "f"))
            dist = np.minimum(delta, dist)
    return np.sqrt(dist) / 64


class Appearance(Ranker):
    @staticmethod
    def compare(c, ref):
        return nearest(c, references(c, ref))


class Spatial(Ranker):
    @staticmethod
    def compare(c, ref):
        return nearby(c, references(c, ref)[:3].mean(0))


class Joint(Ranker):
    @staticmethod
    def compare(c, ref):
        near = references(c, ref)
        typical = near[:3].mean(0)
        return np.stack(
            [
                np.linalg.norm((c - typical) / 64, axis=2),
                nearest(c, near),
                nearby(c, typical),
            ]
        )

    @staticmethod
    def candidates(fields, prompt):
        masks = [prompt]
        for field in fields:
            masks.extend(list(proposals(field, prompt))[1:])
        return masks, np.concatenate(
            [describe(f, prompt, masks) for f in fields], axis=1
        )


def practice(method, images, rng, valid=None, *, irregular=False, donor_image=None):
    field, prompt, truth = example(
        images,
        rng,
        valid,
        irregular=irregular,
        compare=method.compare,
        donor_image=donor_image,
    )
    masks, features = method.candidates(field, prompt)
    return features, np.array(
        [2 * (p & truth).sum() / (p.sum() + truth.sum()) for p in masks], "f"
    )


def examples(method, images, seed, count=500):
    rng = np.random.default_rng(seed)
    return tuple(
        map(np.stack, zip(*(practice(method, images, rng) for _ in range(count))))
    )


class Inspector(BaseInspector):
    """Learn which normal comparison and growth level give the best overlap."""

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        previous = Previous.learn(sources, images, valid, seed, extra=extra)
        groups = [examples(Joint, bank(source[:96]), seed) for source in sources]
        return cls(previous, bank(images[:96]), Joint.learn(groups, seed))
