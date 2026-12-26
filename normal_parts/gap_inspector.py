"""Refine warnings with the neural gap classifier calibrated on simulated cuts."""

from dataclasses import dataclass

import numpy as np

from .consent_inspector import ConsentInspector
from .gap_practice import descriptors, fit, predict
from .gap_support import supported
from .local_depth import depth
from .masked_outline import eligible, stability


@dataclass
class GapInspector:
    prior: ConsentInspector
    model: tuple | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = ConsentInspector.learn(train, val, seed)
        model = (
            fit(train, val, seed)
            if prior.route == "mobile" and eligible(stability(train))
            else None
        )
        return cls(prior, model)

    def predict(self, image):
        return self.refine(image, self.prior.predict(image))

    def refine(self, image, prior):
        if self.model is None or not prior.any():
            return prior
        model, net, thresholds, _ = self.model
        gaps = model.masks(image)
        part = prior & gaps["joint"]
        if not part.any() or (prior & gaps["grow9"]).sum() < prior.sum() / 2:
            return prior
        features = descriptors(depth(model.outline, image), model.spread, part)
        seeds = np.zeros_like(part)
        seeds[part] = predict(net, features) > thresholds["retain95"]
        return supported(prior, seeds, (12,)).get("12", prior)
