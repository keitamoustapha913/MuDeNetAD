"""Align a mobile pair without letting one anchor explain its neighbor."""

from dataclasses import dataclass

import numpy as np

from . import extent_dense
from .mobile_extent import locate
from .paired_direction import candidates, sample
from .paired_extent import lengths


def degree(g):
    d = g[:, 0, -1] - g[:, 0, 0]
    return np.rad2deg(np.arctan2(d[:, 1], d[:, 0])) % 360


def normalized(a):
    x = a.astype("f")
    z = x - x.mean((-1, -2), keepdims=True)
    return z / (z.std((-1, -2), keepdims=True) + 1)


def stemfit(m, train, rows):
    arrays = []
    for im, p in zip(train, rows, strict=True):
        _, g, _ = m.length.observe(im, p)
        arrays.append(sample(im, p[:2], m.length.radius, degree(g)[:, None])[0][:, 0])
    return normalized(np.median(np.concatenate(arrays), axis=0))


def stemangle(template, im, p, radius, exclude=True):
    a = candidates(im, p[:2], radius)
    scores = np.einsum("pqij,ij->pq", normalized(a), template) / template.size
    if not exclude:
        return scores
    delta = p[:2, :2][::-1] - p[:2, :2]
    xy = np.c_[
        np.cos(np.deg2rad(np.arange(0, 360, 3))),
        np.sin(np.deg2rad(np.arange(0, 360, 3))),
    ]
    dist = np.linalg.norm(
        delta[:, None, :] - np.clip(delta @ xy.T, 0, radius * 3)[:, :, None] * xy[None],
        axis=-1,
    )
    scores[dist < radius * 1.25] = -1
    return scores


def stemview(template, m, im, p, exclude=True):
    r = m.length.radius
    scores = stemangle(template, im, p, r, exclude)
    angles = scores.argmax(1) * 3
    v, g = sample(im, p[:2], r, angles[:, None], compact=False)
    return v[:, 0], g[:, 0], scores.max(1)


@dataclass
class Stem:
    pair: object
    template: np.ndarray

    @classmethod
    def learn(cls, pair, train):
        rows = [locate(pair.detector, im) for im in train[::3]]
        return cls(pair, stemfit(pair, train[::3], rows))

    def propose(self, image, exclude=True):
        p = locate(self.pair.detector, image)
        views, grid, scores = stemview(self.template, self.pair, image, p, exclude)
        model = self.pair.length.model
        observed = lengths(model.net, views[None])[0]
        repairs = model.intervals(observed)
        return (
            model.project(image.shape[:2], views, grid, observed, repairs, correct=True)
            if repairs and scores.min() > 0
            else np.zeros(image.shape[:2], bool)
        )

    def predict(self, image, prior, inventory):
        if prior.any():
            record = extent_dense.observe(image, inventory.dense)
            if record[0][2] > inventory.limits[2]:
                return prior
            raw = extent_dense.outline(
                image.shape[:2], record, inventory.limits, inventory.dense[-1]
            )
            if not np.array_equal(prior, raw) or not np.array_equal(
                prior, inventory.inspect(image)[1]
            ):
                return prior
        proposal = self.propose(image)
        return proposal if proposal.any() else prior
