"""Measure fine detail in the coordinate system of each discovered support."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np

from .site_aligned_support import Registration, components, crops
from .site_fine_change import FineChange


def evidence(score):
    # Limit the contribution of any one pixel to a connected warning.
    return components(np.minimum(score, 2.5), 1.5)


def outline(score, limit):
    weights, labels = evidence(score)
    strong = weights[labels] > limit
    if not strong.any():
        return strong
    _, support = cv.connectedComponents((score > 0.5).astype(np.uint8))
    return np.isin(support, np.unique(support[strong]))


def groups(rows):
    by_type = {}
    for row in rows:
        for label, tile, _ in row:
            by_type.setdefault(label, []).append(tile)
    return by_type


@dataclass
class PartDetail:
    registration: Registration
    models: dict
    mode: str
    limit: float = np.inf

    def tiles(self, oriented, bridge):
        if self.mode == "coarse":
            return crops(oriented, bridge, self.registration.margin)
        return self.registration.aligned(oriented, bridge)

    def fields(self, row):
        for label, tile, matrix in row:
            if label in self.models:
                model = self.models[label]
                yield model.score(model.strength(tile), model.reference), matrix

    @classmethod
    def learn(cls, bridge, train, validation, seed, mode="aligned", registration=None):
        if mode not in ("aligned", "coarse"):
            raise ValueError("Expected aligned or coarse support crops")
        reg = registration or Registration.learn(train, bridge)
        if reg is None:
            return None
        self = cls(reg, {}, mode)
        rows = [
            list(self.tiles(bridge.orient(im), bridge))
            for im in chain(train, validation)
        ]
        training = groups(rows[: len(train)])
        valid = groups(rows[len(train) :])
        for label, tiles in training.items():
            if len(valid.get(label, ())) >= 2:
                self.models[label] = FineChange.learn(tiles, valid[label], seed)
        if not self.models:
            return None
        peaks = [
            max((evidence(a)[0].max() for a, _ in self.fields(row)), default=0.0)
            for row in rows
        ]
        self.limit = 1.2 * max(
            np.percentile(peaks[: len(train)], 99.5), max(peaks[len(train) :])
        )
        return self

    def predict(self, bridge, image, prior):
        if prior.any():
            return prior
        oriented = bridge.orient(image)
        out = np.zeros(oriented.shape[:2], bool)
        for score, matrix in self.fields(self.tiles(oriented, bridge)):
            mask = outline(score, self.limit)
            if mask.any():
                out |= (
                    cv.warpAffine(
                        mask.astype(np.uint8),
                        matrix,
                        out.shape[::-1],
                        flags=cv.INTER_NEAREST,
                    )
                    > 0
                )
        return out.T if bridge.axis else out
