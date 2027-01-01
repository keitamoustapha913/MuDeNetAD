"""Agree on the extent of an oversized object before replacing a larger warning."""

from dataclasses import dataclass

import numpy as np

from spill_object import SpillObject, replace


def agreed(masks, areas, original):
    if len(masks) != len(areas) or len(masks) < 2:
        raise ValueError("Missing fit")
    active = [mask for mask in masks if mask is not None]
    if len(active) < 2 or not original:
        return None
    if any(a.dtype != bool or a.shape != active[0].shape for a in active):
        raise ValueError("Invalid grid")
    proposal = np.stack(active).sum(0) >= 2
    limits = np.median(areas, axis=0)
    return proposal if replace(limits, original, int(proposal.sum()), "large") else None


@dataclass
class SpillVote:
    models: list

    @classmethod
    def fit(cls, train, valid, seeds=(42, 7, 13, 29)):
        if len(set(seeds)) != len(seeds) or len(seeds) < 2:
            raise ValueError("Use distinct seeds")
        models = [SpillObject.fit(train, valid, s, wide=True) for s in seeds]
        fitted = [m for m in models if m is not None]
        return cls(fitted) if len(fitted) >= 2 else None

    def predict(self, image, prior):
        if not prior.any():
            return prior
        new = agreed(
            [m.propose(image) for m in self.models],
            [m.areas for m in self.models],
            int(prior.sum()),
        )
        return prior if new is None else new
