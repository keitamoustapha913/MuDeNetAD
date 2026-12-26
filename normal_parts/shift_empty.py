"""Recheck a positive mobile vote when every shifted view is silent."""

import numpy as np

from .agreement_inspector import AgreementInspector
from .data import translate
from .gloss_guard import GuardedInspector
from .spatial_tip import find_stage


def recheck(image, prior, models):
    if len(models) != 6:
        raise ValueError("Expected six mobile fits")
    if not prior.any():
        return prior
    shifted = translate(image, (1, -1))
    # Restrict to the shared field of view, as in shift_probe.compare.
    for model in models:
        if model.predict(shifted)[:-1, 1:].any():
            return prior
    return np.zeros_like(prior)


class ShiftEmptyInspector:
    def __init__(self, prior):
        self.prior = prior
        self.route = prior.route

    @classmethod
    def learn(cls, train, val, seed):
        return cls(GuardedInspector.learn(train, val, seed))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.route != "mobile":
            return prior
        return recheck(image, prior, find_stage(self.prior, AgreementInspector).models)
