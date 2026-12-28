"""Measure reversed spatial order between neighboring material predictions."""

from dataclasses import dataclass
from itertools import combinations

import cv2 as cv
import numpy as np

from .repeatable import interior
from .site_region_transfer import full, probabilities


def inversions(first, second, n):
    """Fraction of all ordered positions carrying a reversed pair, excluding ties."""
    ranks = np.searchsorted(np.sort(second), first, side="right")
    return (len(first) * len(second) - ranks.sum()) / n**2


@dataclass
class Pair:
    i: int
    j: int
    core: np.ndarray
    axis: np.ndarray

    @classmethod
    def adjacent(cls, masks):
        for i, j in combinations(range(len(masks)), 2):
            a, b = masks[i], masks[j]
            if not (cv.dilate(np.uint8(a), np.ones((3, 3), np.uint8)) & b).any():
                continue
            core = interior(a | b)
            direction = np.argwhere(a).mean(0) - np.argwhere(b).mean(0)
            if np.any(direction):
                yield cls(i, j, core, np.argwhere(core) @ direction)

    def scores(self, p):
        a, b = p[self.core, self.i], p[self.core, self.j]
        return np.array(
            [
                inversions(self.axis[a > cut], self.axis[b > cut], len(a))
                for cut in (0.5, 0.99)
            ]
        )


@dataclass
class Interleaving:
    names = ("pair_order", "strong_order", "joint_order", "midpoint_order")
    ref: object
    pairs: list
    limits: np.ndarray

    @classmethod
    def learn(cls, ref, val):
        if ref is None:
            return None
        pairs = list(Pair.adjacent(ref.masks))
        if not pairs:
            return None
        rows = []
        for im in val:
            p = probabilities(ref.model, im)
            rows.append([pair.scores(p) for pair in pairs])
        return cls(ref, pairs, np.max(rows, axis=0))

    def options(self, im, prior):
        result = [prior] * len(self.names)
        if not prior.any():
            return result
        p = None
        for pair, limit in zip(self.pairs, self.limits, strict=True):
            a, b = [full(self.ref.masks[i], prior.shape) for i in (pair.i, pair.j)]
            if prior[a].all() == prior[b].all():
                continue
            if p is None:
                p = probabilities(self.ref.model, im)
            scores = pair.scores(p)
            raw, strong = scores > limit
            # A confident reversal must also exceed the healthy rate for all votes.
            confirmed = scores[1] > limit.max()
            midpoint = scores[1] > limit.mean()
            for i, flag in enumerate((raw, strong, confirmed, midpoint)):
                if flag:
                    result[i] = result[i] | a | b
        return result
