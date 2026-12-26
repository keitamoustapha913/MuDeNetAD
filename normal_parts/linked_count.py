"""Preserve an inventory alarm when a texture replacement is spatially unrelated."""

from dataclasses import dataclass

import numpy as np

from .abundance_inspector import AbundanceInspector


def resolve(count, result, texture):
    if (
        count.any()
        and result.any()
        and not (count & result).any()
        and texture is not None
        and np.array_equal(result, texture)
    ):
        return count
    return result


@dataclass
class LinkedCount:
    prior: AbundanceInspector

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        return cls(AbundanceInspector.learn(train, val, seed))

    def predict(self, image):
        result = self.prior.predict(image)
        trace = self.prior.prior
        if self.route != "repeated" or trace.detector is None or not result.any():
            return result
        count = trace.detector.joint.composition.predict(image)
        if not count.any() or (count & result).any():
            return result
        options = trace.prior.outline.masks(image)
        if "raw" not in options or "color" in options:
            return result
        return resolve(count, result, options.get("prefer"))
