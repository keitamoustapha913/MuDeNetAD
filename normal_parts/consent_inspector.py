"""Grow a mobile warning where a calibrated neural outline supports it."""

from dataclasses import dataclass

import numpy as np

from .finish_inspector import FinishInspector
from .outline_consent import agreements, fit, values


@dataclass
class ConsentInspector:
    prior: FinishInspector
    model: tuple | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = FinishInspector.learn(train, val, seed)
        model = fit(train, val, seed) if prior.route == "mobile" else None
        return cls(prior, model)

    def predict(self, image):
        return self.refine(image, self.prior.predict(image))

    def refine(self, image, prior):
        if self.model is None or not prior.any():
            return prior
        net, area, levels = self.model
        field = values(net, image)
        field[~area] = -np.inf
        result = prior.copy()
        for _, _, _, part in agreements(field, prior, {"rare": levels["rare"]}):
            result |= part
        return result
