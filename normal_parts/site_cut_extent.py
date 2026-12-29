"""Refine radial cut outlines while preserving the original alarm decisions."""

from dataclasses import dataclass
from functools import partial

import numpy as np

from . import site_radial_cut as radial
from .site_cut_choice import Choice, candidates, describe
from .site_interior import centers


@dataclass
class CutExtent:
    base: radial.RadialCut
    net: object
    choice: Choice | None = None

    @classmethod
    def learn(cls, train, validation, seed):
        base = radial.RadialCut.learn(train, validation, seed)
        if base is None:
            return None
        parts = radial.strips(train, base.support)
        net = radial.fit(parts, seed, edit=partial(radial.simulate, fade=4))
        model = cls(base, net)
        model.choice = Choice.learn(model, radial.strips(validation, base.support))
        return model

    @property
    def limits(self):
        return self.base.limits

    def options(self, image, prior):
        if prior.any():
            return (prior,) * 4
        points = centers(image, self.base.support)
        if not points:
            return (prior,) * 4
        radius = self.base.support.scale
        strips = [radial.unwrap(image, p, radius) for p in points]
        maps = radial.fields(self.base.net, strips)
        result = [np.zeros_like(prior) for _ in range(4)]
        for p, strip, raw in zip(points, strips, maps, strict=True):
            score = radial.responses(raw)[self.base.offset]
            if score.max() <= self.limits[self.base.offset]:
                continue
            original = radial.project(prior.shape, p, radius, raw, score)
            if not original.any():
                continue
            refined = radial.fields(self.net, [strip])[0]
            low = radial.project(prior.shape, p, radius, raw, score, threshold=0.1)
            result[0] |= original
            result[1] |= low
            faded = radial.project(
                prior.shape, p, radius, np.maximum(raw, refined), score
            )
            result[2] |= faded
            features = describe(raw, refined, candidates(raw, refined, score))
            index = self.choice.choose(features) if self.choice else 0
            result[3] |= (original, low, faded)[index]
        return tuple(result)

    def predict(self, image, prior):
        return self.options(image, prior)[-1]
