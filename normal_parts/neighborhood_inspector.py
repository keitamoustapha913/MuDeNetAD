"""Use neighboring material as extra evidence for otherwise unmarked images."""

from dataclasses import dataclass

from .material_neighbors import PixelCalibration
from .texture_inspector import TextureInspector


@dataclass
class NeighborhoodInspector:
    prior: TextureInspector
    local: PixelCalibration | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = TextureInspector.learn(train, val, seed)
        local = (
            PixelCalibration.learn(train, val, seed)
            if prior.route == "material"
            else None
        )
        return cls(prior, local)

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.local is None or previous.any():
            return previous
        return self.local.masks(image)["predicted_3_0.25"]
