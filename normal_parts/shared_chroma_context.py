"""Look for excess color at a location, corroborated by a learned patch score."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch

from .shared_patch_mixture import features, scores, train
from .shared_thread_extent import Inspector as Previous


def chroma(image):
    small = cv.resize(image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
    return np.ptp(small.astype("f"), axis=2)


def evidence(image, reference, nets):
    excess = cv.GaussianBlur(np.maximum(0, chroma(image) - reference), (5, 5), 0.85)
    support = np.logaddexp(scores(nets, image), 0) * excess
    return np.concatenate([excess[None], support])


def outline(excess, seed, limit, shape):
    if not seed.any():
        return np.zeros(shape, bool)
    _, labels = cv.connectedComponents((excess > limit / 2).astype("B"))
    selected = np.isin(labels, np.unique(labels[seed]))
    return cv.resize(selected.astype("f"), shape[::-1]) > 0.5


@dataclass
class Review:
    reference: np.ndarray
    nets: list
    limits: np.ndarray

    @classmethod
    def learn(cls, images, calibration, seed, *, compare=True):
        reference = cv.dilate(
            np.max([chroma(im) for im in images], axis=0), np.ones((5, 5), "B")
        )
        x = torch.from_numpy(
            np.concatenate([features(im).reshape(-1, 23) for im in images])
        )
        nets = [
            train(x, seed, mode) for mode in ((False, True) if compare else (False,))
        ]
        del x
        limits = np.max(
            [evidence(im, reference, nets).max((1, 2)) for im in calibration], axis=0
        )
        return cls(reference, nets, limits)

    def options(self, image, prior):
        names = ("color", "shuffle", "mixture")[: len(self.nets) + 1]
        outputs = dict.fromkeys(("prior", *names), prior)
        if prior.any():
            return outputs
        maps = evidence(image, self.reference, self.nets)
        high = maps > self.limits[:, None, None]
        for name, accepted in zip(names, high, strict=True):
            outputs[name] = outline(
                maps[0], high[0] & accepted, self.limits[0], prior.shape
            )
        return outputs


@dataclass
class Inspector:
    base: Previous
    review: Review

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        """Use the first 96 healthy images for fitting and the rest for calibration."""
        base = Previous.learn(sources, images[:96], valid, seed)
        review = Review.learn(
            images[:96], chain(images[96:], extra, valid), seed, compare=False
        )
        return cls(base, review)

    def predict(self, image):
        prior = self.base.predict(image)
        return self.review.options(image, prior)["shuffle"]
