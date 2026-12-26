"""Refine existing mobile warnings using connected color and learned support."""

from dataclasses import dataclass

import torch

from .linked_count import LinkedCount
from .prompt_check import segment
from .prompt_color import expand
from .prompt_outline import bank, learn


@dataclass
class OutlineExtension:
    color: object
    network: object

    @classmethod
    def fit(cls, train, color, seed):
        if color is None:
            return None
        tiles = bank(train)
        if not tiles:
            return None
        with torch.random.fork_rng(devices=[]):
            return cls(color, learn(tiles, seed))

    def refine(self, image, mask):
        if not mask.any():
            return mask
        supports = self.color.masks(image)
        if not supports:
            return mask
        probability = segment(self.network, image, mask)
        return expand(mask, supports, probability, 0.75)


@dataclass
class ExtendedInspector:
    prior: LinkedCount
    extension: OutlineExtension | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = LinkedCount.learn(train, val, seed)
        return cls(prior, OutlineExtension.fit(train, prior.prior.color, seed))

    def predict(self, image):
        mask = self.prior.predict(image)
        return mask if self.extension is None else self.extension.refine(image, mask)
