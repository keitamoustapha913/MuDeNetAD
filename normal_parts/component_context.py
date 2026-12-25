"""One normal-only predictor for stationary, repeated and freely moving parts."""

from dataclasses import dataclass

from .axis_refinement import AxisRefinement
from .interior_net import InteriorAgreement
from .mobile_completion import MobileCompletion
from .mobile_context import MobileContext
from .part_contrast import PartContrast


@dataclass
class ComponentContext:
    predictor: AxisRefinement | MobileContext
    interior: InteriorAgreement | None
    logical: object = None

    @classmethod
    def learn(cls, train, val, seed=42):
        shared = AxisRefinement.learn(train, val, seed)
        # Reuse the fitted mobile inventory, including its original normal
        # validation statistics. Later stationary checks pass this branch through.
        stage = shared
        while not isinstance(stage, PartContrast):
            stage = stage.prior
        logic = stage.prior.prior.logical
        if logic.route != "mobile":
            return cls(shared, None, logic)
        completion = MobileCompletion.extend(stage, train, val, seed)
        context = MobileContext.extend(completion, train, val, seed)
        return cls(
            context, InteriorAgreement.learn(logic.base.types, train, val, seed), logic
        )

    def predict(self, image):
        prior = self.predictor.predict(image)
        return self.interior.refine(image, prior) if self.interior else prior
