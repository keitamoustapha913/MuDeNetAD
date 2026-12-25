"""Refine mobile color masks and search empty predictions for faint texture."""

from dataclasses import dataclass

from .color_corruption import ColorCorruption
from .component_context import ComponentContext
from .conditional_color import ConditionalColor
from .mobile_context import MobileContext
from .weak_texture import WeakTexture


@dataclass
class SurfaceContext:
    prior: ComponentContext
    color: ConditionalColor | None = None
    support: ColorCorruption | None = None
    texture: WeakTexture | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = ComponentContext.learn(train, val, seed)
        if not isinstance(prior.predictor, MobileContext):
            return cls(prior)
        logic = prior.predictor.logical
        radius = (
            float(getattr(logic.detector, "radius", 3)) * max(train.shape[1:3]) / 96
        )
        return cls(
            prior,
            ConditionalColor.learn(train, val, seed),
            ColorCorruption.learn(train, val, seed),
            WeakTexture.learn(train, val, logic.base.region, radius, seed),
        )

    def predict(self, image):
        mask = self.prior.predict(image)
        if mask.any():
            return self.color.refine(image, mask, self.support) if self.color else mask
        return self.texture.refine(image, mask) if self.texture else mask
