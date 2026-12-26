"""Resolve a multi-region warning only when a single compact finish is unusual."""

from dataclasses import dataclass

from .compact_finish import CompactFinish
from .confirmed_dim import DimInspector


@dataclass
class FinishInspector:
    prior: DimInspector
    finish: CompactFinish | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = DimInspector.learn(train, val, seed)
        model = CompactFinish.learn(train, val) if prior.route == "mobile" else None
        return cls(prior, model)

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.finish is None or not prior.any():
            return prior
        return self.finish.masks(image, prior).get("surface", prior)
