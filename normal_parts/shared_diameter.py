"""Use learned changes in opening scale to complete partial outlines."""

import numpy as np

from .peak_set import discover
from .site_ring_scale import RingScale


class Diameter:
    def __init__(self, model):
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        pop = discover(train[::8])
        if not pop.count or pop.separation <= 1:
            return None
        model = RingScale.from_population(pop, train, valid, seed)
        return None if model is None else cls(model)

    def options(self, image):
        blank = np.zeros(image.shape[:2], bool)
        mask = self.model.options(image, blank)[1]
        if mask.any():
            yield "scale", (1.0, mask)


def select(prior, options, method="selected"):
    if not prior or "scale" not in options:
        return None
    size = options["scale"][1]
    if method == "all" or 1.2 * prior < size < 2 * prior:
        return "scale"
    return None


class DiameterReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_arc import ArcReview

        prior = ArcReview.learn(train, valid, seed)
        return cls(
            prior,
            Diameter.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or not prior.any():
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        mask = options[key][1]
        return mask if (mask & prior).sum() > prior.sum() / 2 else prior
