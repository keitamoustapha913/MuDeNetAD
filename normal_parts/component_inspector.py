"""Check linked components for coherent local changes after earlier inspections."""

from dataclasses import dataclass

from .neighborhood_inspector import NeighborhoodInspector
from .novelty_support import SupportedNovelty


@dataclass
class ComponentInspector:
    prior: NeighborhoodInspector
    local: SupportedNovelty | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = NeighborhoodInspector.learn(train, val, seed)
        local = None
        if prior.route == "context":
            shape = prior.prior.prior
            shared = shape.prior.prior.prior
            local = SupportedNovelty.learn(
                shared.detector.composition, train, val, seed
            )
        return cls(prior, local)

    def predict(self, image):
        previous = self.prior.predict(image)
        if previous.any() or self.local is None:
            return previous
        return self.local.masks(image).get("any_0.5", previous)
