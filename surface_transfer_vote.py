"""Count a pixel once per fit seed and require support from two seeds."""

from dataclasses import dataclass

import numpy as np

from normal_parts.site_exposure import discover, downsample, fit
from surface_transfer import MODES, models


def vote(groups, curve_only=False):
    if len(groups) < 2:
        raise ValueError("Need at least two different seeds")
    votes = []
    for masks in groups.values():
        if len(masks) != len(MODES) or any(
            m.dtype != bool or m.shape != masks[0].shape for m in masks
        ):
            raise ValueError("Invalid group")
        votes.append(masks[0] if curve_only else np.logical_or.reduce(masks))
    return np.stack(votes).sum(0) >= 2


@dataclass
class SurfaceVote:
    groups: dict

    @classmethod
    def fit(cls, train, valid, seeds):
        seeds = tuple(seeds)
        if len(set(seeds)) != len(seeds) or len(seeds) < 2:
            raise ValueError("Need distinct seeds")
        small = downsample(train)
        groups = {}
        for seed in seeds:
            support = discover(fit(small, seed), train)
            if support is not None:
                groups[seed] = list(models(support, train, valid, seed, MODES))
        return cls(groups) if len(groups) >= 2 else None

    def predict(self, image, prior):
        if prior.any():
            return prior
        return vote(
            {
                s: [net.predict(image, prior) for net in nets]
                for s, nets in self.groups.items()
            }
        )
