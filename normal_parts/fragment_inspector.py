"""Combine corroborated silhouette loss with direct missing-fragment searches."""

from dataclasses import dataclass

import numpy as np

from .background_intrusion import Intrusion
from .fragment_search import FragmentSearch
from .outline_inspector import ShapeInspector
from .proposal_diffusion import BoundaryInspector


@dataclass
class FragmentInspector:
    prior: BoundaryInspector
    fragments: FragmentSearch | None = None
    depth: object = None
    background: Intrusion | None = None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = BoundaryInspector.learn(train, val, seed)
        if prior.route != "mobile":
            return cls(prior)
        shape = prior.prior
        while not isinstance(shape, ShapeInspector):
            shape = shape.prior
        fragments = FragmentSearch.learn(train, val, seed)
        background = (
            Intrusion.learn(train, val, seed, compact=True)
            if shape.depth is not None
            else None
        )
        return cls(prior, fragments, shape.depth, background)

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.background is not None:
            gap = self.depth.masks(image)["grow9"]
            if gap.any():
                patch = self.background.masks(image).get("1_9")
                if patch is not None and 2 * np.count_nonzero(
                    gap & patch
                ) > np.count_nonzero(gap | patch):
                    return gap | patch
        if not previous.any() and self.fragments is not None:
            return self.fragments.masks(image).get("train_peak_1", previous)
        return previous
