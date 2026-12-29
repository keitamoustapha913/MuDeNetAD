"""Inspect surfaces of movable components inside the learned material regions."""

from dataclasses import dataclass

import torch

from . import site_exposure
from .site_curved import Curved
from .site_furrow import Furrow
from .site_interior import Interior


@dataclass
class MovingSurface:
    checks: list

    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, train, validation, seed):
        modes = site_exposure.fit(site_exposure.downsample(train), seed)
        support = site_exposure.discover(modes, train)
        if support is None:
            return None
        checks = []
        for method in (Interior, Curved, Furrow):
            model = method.learn(support, train, validation, seed)
            if model is not None:
                # Allow modest variation in the healthy peak of synthetic-mark scores.
                if method is Curved:
                    model.limits[1] *= 1.10
                checks.append(model)
        return cls(checks) if checks else None

    def predict(self, image, prior):
        if prior.any():
            return prior
        for model in self.checks:
            # Each comparison returns the neural option last.
            proposal = model.options(image, prior)[-1]
            if proposal.any():
                return proposal
        return prior
