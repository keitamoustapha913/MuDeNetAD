"""Look for unexplained texture only if the shape inspector found nothing."""

from dataclasses import dataclass

from .inventory_texture import InventoryTexture
from .outline_inspector import ShapeInspector


@dataclass
class TextureInspector:
    prior: ShapeInspector
    texture: InventoryTexture | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = ShapeInspector.learn(train, val, seed)
        texture = None
        if prior.route == "mobile":
            inventory = prior.prior.prior.prior.detector.composition.model
            texture = InventoryTexture.learn(inventory, train, val, seed)
        return cls(prior, texture)

    def predict(self, image):
        mask = self.prior.predict(image)
        if self.texture is None or mask.any():
            return mask
        return self.texture.masks(image).get("neural_0", mask)
