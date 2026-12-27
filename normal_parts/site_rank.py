"""Reconcile a third candidate with an inventory learned from normal pairs."""

from dataclasses import dataclass

import numpy as np

from .area_landmarks import learn_landmarks
from .axis_balance import AxisBalance
from .mobile_extent import locate
from .rank_surplus import RankSurplus


@dataclass
class RankedInventory:
    detector: object
    surplus: RankSurplus

    @classmethod
    def learn(cls, train, val, seed):
        detector = learn_landmarks(train, seed, refine=True)
        if detector is None or detector.count != 2:
            return None

        def bank(images):
            return np.stack([locate(detector, im) for im in images])

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": bank(train),
            "val": bank(val),
        }
        axis = AxisBalance.learn(train, val, rows, seed)
        model = RankSurplus.learn(axis, train, val, rows, seed)
        return None if model is None else cls(detector, model)

    def inspect(self, image):
        row = locate(self.detector, image)
        return self.surplus.inspect(image, row, check_overlap=True)

    def predict(self, image, prior):
        options, scores = self.inspect(image)
        if scores["raw"] <= 0:
            return prior
        return options.get("disjoint", prior)
