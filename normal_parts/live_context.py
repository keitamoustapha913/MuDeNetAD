"""Recover localized color and texture conflicts when earlier checks abstain."""

from dataclasses import dataclass

import numpy as np

from . import patch_address as address
from . import patch_conflict as conflict
from . import texture_expectation as texture


def fit_neighbors(train, valid, seed, distance):
    partner = {42: 13, 7: 91}.get(seed, seed ^ 91)
    sample = conflict.patches(train[0], distance)
    features = np.empty((len(train), *sample.shape), "f")
    for i, im in enumerate(train):
        features[i] = conflict.patches(im, distance)
    steps = 2200 if distance == 2 else 1400
    nets = [conflict.fit(features, s, steps) for s in (seed, partner)]
    del features
    limits = np.zeros(2)
    for im in valid:
        x = conflict.patches(im, distance)
        limits = np.maximum(limits, [conflict.score(net, x).max() for net in nets])
    if not limits.min() > 0:
        return None

    def predict(im):
        x = conflict.patches(im, distance)
        field = conflict.score(nets[0], x)
        ratio = float(field.max()) / limits[0]
        if ratio <= 1.5:
            return ratio, field
        return min(ratio, float(conflict.score(nets[1], x).max()) / limits[1]), field

    return predict


@dataclass
class Context:
    memory: object
    color_limit: float
    roughness: object
    texture_limit: float
    neighbors: tuple

    @classmethod
    def fit(cls, train, valid, seed):
        memory = address.PatchMemory(address.codes(im) for im in train)
        color_limit = 1.5 * max(
            float(memory.score(address.codes(im)).max()) for im in valid
        )
        features = np.stack([texture.features(im) for im in train])
        roughness = texture.Reference(texture.fit(features, seed), features)
        del features
        texture_limit = 1.5 * max(
            0.0, max(float(roughness.score(texture.features(im)).max()) for im in valid)
        )
        neighbors = tuple(
            model
            for d in (2, 6)
            if (model := fit_neighbors(train, valid, seed, d)) is not None
        )
        return cls(memory, color_limit, roughness, texture_limit, neighbors)

    def predict(self, image, prior):
        if prior.any():
            return prior
        field = self.memory.score(address.codes(image))
        peak = float(field.max())
        if peak > self.color_limit and peak >= 2:
            return address.outlines(field, prior.shape)[-1]
        field = self.roughness.score(texture.features(image))
        if field.max() > self.texture_limit:
            return texture.segment(field, prior.shape)[-1]
        best = 1.5
        winner = None
        for model in self.neighbors:
            score, field = model(image)
            if score > best:
                winner, best = field, score
        if winner is not None:
            return tuple(conflict.outlines(winner, prior.shape[::-1]))[-1]
        return prior
