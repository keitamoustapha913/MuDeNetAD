"""Look for unusual material on silent images in the learned material route."""

from dataclasses import dataclass

from .density_mass import DensityMass
from .trim_inspector import TrimInspector


@dataclass
class DensityInspector:
    prior: TrimInspector
    density: DensityMass | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = TrimInspector.learn(train, val, seed)
        return cls(
            prior,
            DensityMass.learn(train, val, seed) if prior.route == "material" else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.density is None or prior.any():
            return prior
        return self.density.masks(image).get("3_both_0.5", prior)
