"""Reconsider small existing warnings when learned material evidence is extensive."""

import numpy as np

from .ring_exchange import fields, proposals, train_models


def revise(old_area, area, factor=2):
    return old_area > 0 and area > factor * old_area


class RevisionInspector:
    def __init__(self, prior_inspector, train, val, seeds=(42, 7)):
        self.prior = prior_inspector
        if self.route == "material":
            if len(seeds) != 2 or len(set(seeds)) != 2:
                raise ValueError("Two distinct starts required")
            self.models = train_models(train, seeds, widths=(24,))
            self.limit = max(self.propose(im)[0] for im in val)

    @property
    def route(self):
        return self.prior.route

    def propose(self, im):
        a, b = fields(im, self.models).values()
        return proposals(np.minimum(a, b), im.shape[:2])

    def predict(self, im):
        old = self.prior.predict(im)
        if self.route != "material" or not old.any():
            return old
        score, mask = self.propose(im)
        if score > self.limit and revise(old.sum(), mask.sum()):
            return mask
        return old
