"""Recheck empty mobile predictions for scaled motifs and unexplained texture."""

from dataclasses import dataclass

from .mobile_context import MobileContext
from .residual_object import ResidualObject
from .scaled_motif import ScaledMotif
from .surface_context import SurfaceContext


@dataclass
class SpareContext:
    prior: SurfaceContext
    scaled: ScaledMotif | None = None
    residual: ResidualObject | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = SurfaceContext.learn(train, val, seed)
        predictor = prior.prior.predictor
        if not isinstance(predictor, MobileContext):
            return cls(prior)
        logic = predictor.logical
        mobile = logic.base
        return cls(
            prior,
            ScaledMotif.learn(mobile.types, train, val),
            ResidualObject.learn(
                logic.detector, mobile.length, mobile.types, mobile.region, val
            ),
        )

    def predict(self, image):
        result = self.prior.predict(image)
        if self.scaled and not result.any():
            result = self.scaled.refine(image, result)
        if self.residual and not result.any():
            result = self.residual.refine(image, result)
        return result
