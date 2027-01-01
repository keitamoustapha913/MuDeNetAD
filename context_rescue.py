"""Cross-check a local appearance alarm with a separately trained edge model."""

import numpy as np

from context_streak import Streak
from local_outline import LocalOutline


def accepted(local, edges):
    return any(
        np.any(local & region) for key, region in edges if key in ("net0", "net1")
    )


class Rescue:
    def __init__(self, local, edges):
        self.local = local
        self.edges = edges

    @classmethod
    def learn(cls, train, valid, seeds=(42, 7)):
        local = LocalOutline(train, valid)
        edges = Streak.learn(train, valid, seeds)
        return cls(local, edges)

    def refine(self, im, prior):
        if prior.any() or self.edges is None:
            return prior
        local = self.local.predict(im)
        if local.any() and accepted(local, self.edges.options(im)):
            return local
        return prior
