"""Require neural support for isolated composition alarms on paired layouts."""

from dataclasses import dataclass

import numpy as np
import torch

from . import shared_atlas as atlas
from . import shared_latch as previous
from .shared_tally import Composition, neighbors


@dataclass
class Quorum:
    model: Composition
    distance: float

    @classmethod
    def learn(cls, base, pair):
        if pair is None:
            return None
        while base is not None:
            model = getattr(base, "prior", None)
            if isinstance(model, Composition):
                # Estimate the three-neighbor distance without the query itself.
                ref = model.ref
                mean, _ = neighbors(ref, ref, k=4)
                nearest, _ = neighbors(ref, ref, k=1)
                return cls(model, float(((4 * mean - nearest) / 3).max()))
            base = getattr(base, "base", None)
        return None

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "distance", "disabled", "complete"), prior)
        if not prior.any() or prior.all():
            return result
        query = torch.from_numpy(atlas.patches(image))[None]
        z, d = self.model.fields(query)
        tiles = self.model.masks(z, d)[0].numpy()
        # A refined outline or any additional pixels may have independent support.
        if not np.array_equal(prior, tiles[atlas.index_map(prior.shape)]):
            return result
        blank = np.zeros_like(prior)
        result["disabled"] = blank
        if d.item() <= self.distance:
            result["distance"] = blank
        if not self.model.masks(z, d, "mass").any():
            result["complete"] = blank
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    review: Quorum | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        pair = base.latch.pair if base.latch else None
        return cls(base, Quorum.learn(base, pair))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.review is None
            else self.review.options(image, prior)["complete"]
        )
