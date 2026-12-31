"""Extend a measured position range to nearby silhouette edges."""

from dataclasses import dataclass

import numpy as np

from normal_parts.live_mobile import gray
from travel_extent import scale
from travel_support import ranks, samples
from vacant_area import interior


def extend(lo, hi, radius):
    return np.where(lo <= radius, 0, lo), np.where(1 - hi <= radius, 1, hi)


@dataclass
class Edges:
    lo: np.ndarray
    hi: np.ndarray
    radius: float

    @classmethod
    def learn(cls, rows, seed):
        pos, _ = samples(rows, 42)
        return cls(pos.min((0, 1)), pos.max((0, 1)), scale(rows))

    def maps(self, image):
        mask = interior(gray(image))
        xy = ranks(mask)
        out = {}
        for k, r in [
            ("range", 0),
            ("near", self.radius),
            ("diameter", 2 * self.radius),
        ]:
            lo, hi = extend(self.lo, self.hi, r)
            out[k] = mask & ((xy >= lo) & (xy <= hi)).all(-1)
        return out
