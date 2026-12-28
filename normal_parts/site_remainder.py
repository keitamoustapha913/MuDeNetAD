"""Find unexplained foreground near normal components at stable sites."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import foreign_completion as foreign
from . import repeated_material as material
from .site_directed import Directed


def residual(im, ref, atlas, size):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    free = cv.dilate(np.uint8(ref > np.median(ref) + 20), np.ones((9, 9), "B")) == 0
    labels, areas, _, _ = material.islands(atlas.foreground(im))
    mass = (labels > 0) & (areas[labels] > 0.45 * size)
    mass = cv.dilate(mass.astype("B"), np.ones((5, 5), "B")) > 0
    active = (gray.astype("f") - ref > 12) & free & ~mass
    width = 2 * round(atlas.size[0]) + 1
    prob = cv.blur(active.astype("f"), (width, width))
    labels, areas, _, _ = material.islands(prob > 0.45)
    weights = np.clip(im @ atlas.color, 0, 1)
    scores = np.bincount(labels.ravel(), weights=weights.ravel(), minlength=len(areas))
    scores[0] = 0
    return scores, labels


@dataclass
class Remainder:
    names = ("site_rare", "site_foreign", "site_shape", "site_residual")
    directed: Directed
    table: np.ndarray
    shape: tuple
    ref: np.ndarray
    unseen: np.ndarray
    rare_limit: float
    limit: float

    @classmethod
    def learn(cls, directed, fixed, train, val):
        if directed is None or fixed is None or not len(val) or not len(train):
            return None
        atlas = directed.model.atlas
        shape = material.prototypes(train, fixed.table, atlas.count)
        if shape is None:
            return None
        seen = np.zeros(32768, bool)
        for im in train:
            seen[material.bins(im)] = True
        rare_limit = max(material.novelty(~seen, im).sum() for im in val)
        ref = np.median(
            [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in train[::6]], axis=0
        ).astype("B")
        limit = max(residual(im, ref, atlas, shape[0])[0].max() for im in val)
        return cls(directed, fixed.table, shape, ref, ~seen, rare_limit, limit)

    def options(self, im, prior, previous):
        size, bank, max_fill, min_score = self.shape
        atlas = self.directed.model.atlas
        if not np.array_equal(prior, previous) or prior.sum() > 5 * size:
            return [prior] * len(self.names)
        rare = material.novelty(self.unseen, im)
        if rare.sum() > max(self.rare_limit, np.sqrt(size)) and (
            not prior.any() or rare.sum() > 0.05 * size
        ):
            fit = foreign.fit(atlas, im, rare)
            if fit is not None:
                mask, ridge, known, quality = fit
                if ridge > self.directed.model.weak and known < 0.10 and quality > 1:
                    return [rare, mask, mask, mask]
            return [rare] * len(self.names)
        shape = prior
        if prior.sum() >= size:
            core = material.field(self.table, im) > 0.8
            rest = material.separate(core, prior, size, bank, max_fill, min_score)
            if rest is not prior:
                labels, _, _, order = material.islands(rest)
                piece = labels == order[0]
                if material.fill(piece) > max_fill:
                    shape = piece
                elif np.median(self.ref[piece]) > np.median(self.ref) + 20:
                    shape = np.zeros_like(prior)
        scores, labels = residual(im, self.ref, atlas, size)
        extra = (
            labels == scores.argmax()
            if scores.max() > max(self.limit, np.sqrt(size))
            else shape
        )
        return [prior, prior, shape, extra]
