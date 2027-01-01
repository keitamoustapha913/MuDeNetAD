"""Recover partial rims using healthy radial profiles and simulated gaps."""

import numpy as np

from .peak_set import discover
from .site_rim_gap import RimGap, sample


class Arc:
    def __init__(self, model):
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        pop = discover(train[::8])
        if not pop.count or pop.separation <= 1:
            return None
        bank, calibration = [
            np.stack([sample(im, pop, False)[1] for im in images])
            for images in (train[::4], valid)
        ]
        model = RimGap.fit(pop, bank, calibration, seed)
        return None if model is None else cls(model)

    def options(self, image):
        m = self.model
        inner, outer = np.array(m.bounds) * m.pop.radius / 10
        area = float(np.pi * (outer**2 - inner**2))
        masks = m.review(np.zeros(image.shape[:2], bool), *sample(image, m.pop, False))
        for key, mask in zip(("net", "confirmed"), masks, strict=True):
            if mask.any():
                yield key, (area, mask)


def select(prior, options, method="selected"):
    key = "confirmed" if method == "selected" else method
    if key not in options:
        return None
    area, pixels = options[key]
    if pixels > 0.6 * area or prior > 2 * area:
        return None
    if not prior or prior > max(area / 2, 2 * pixels):
        return key
    return None


class ArcReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_rerank import RerankReview

        prior = RerankReview.learn(train, valid, seed)
        return cls(
            prior, Arc.learn(train, valid, seed) if prior.model is not None else None
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
