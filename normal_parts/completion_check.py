"""Check whether an apparent loss of material is just a thin registration error."""

import cv2 as cv
import numpy as np

from .zone_contrast import separate
from .zone_surface import views


def radius(mask):
    return float(cv.distanceTransform(np.uint8(mask), cv.DIST_L2, 5).max())


def bodies(model, image):
    return [
        separate(r, b, model.channels)[:, :, 0]
        for r, b in zip(views(image, model.regions), model.background, strict=True)
    ]


class CompletionCheck:
    @classmethod
    def learn(cls, model, validation):
        if model is None or not len(validation) or not len(model.regions):
            return None
        self = cls()
        self.model = model
        mass = []
        thickness = []
        for image in validation:
            row = bodies(model, image)
            mass.append(min(z.sum() for z in row))
            thickness.append(np.median([radius(z) for z in row]))
        self.minimum = float(min(mass))
        self.radius = float(
            np.median(thickness) * np.median([n for _, _, n in model.regions]) / 112
        )
        if self.minimum <= 0 or self.radius <= 0:
            return None
        return self

    def disputed(self, image, mask):
        if radius(mask) >= self.radius * 0.5:
            return False
        return all(z.sum() >= self.minimum for z in bodies(self.model, image))

    def resolve(self, image, mask, surface):
        """Give the learned surface detector a second look at disputed templates."""
        if surface is None or not self.disputed(image, mask):
            return mask, ["zone_completion"]
        damage = surface.predict(image)
        if damage is None:
            return np.zeros_like(mask), []
        return damage, ["zone_damage"]
