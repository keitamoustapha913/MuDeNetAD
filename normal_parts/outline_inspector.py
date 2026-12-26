"""Combine the shared inspector, enlarged mobile parts and stable silhouettes."""

from dataclasses import dataclass

from .color_mass_gate import evidence
from .island_detail import DetailInspector
from .local_depth import LocalDepth
from .magnified_parts import MagnifiedParts
from .masked_outline import eligible, stability
from .outline_distance import OutlineDistance


@dataclass
class ShapeInspector:
    prior: DetailInspector
    enlarged: MagnifiedParts | None
    depth: LocalDepth | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = DetailInspector.learn(train, val, seed)
        enlarged = depth = None
        if prior.route == "mobile":
            compact = prior.prior.prior.detector.composition.model.compact
            enlarged = MagnifiedParts.learn(compact, train, val, seed)
        if eligible(stability(train)):
            depth = LocalDepth.learn(OutlineDistance.learn(train, val), train, val)
        return cls(prior, enlarged, depth)

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.enlarged is not None:
            mask = self.enlarged.matcher.masks(image)["extended"]
            if mask.sum() > previous.sum():
                previous = mask
        if self.depth is None:
            return previous
        gap = self.depth.masks(image)["grow9"]
        if not gap.any():
            return previous
        colors = self.prior.prior.colors
        if colors is not None:
            _, peak = evidence(colors.fields(image), colors.limits["1.0"])
            if peak > 1.5:
                return previous
        if previous.any():
            detector = self.prior.prior.prior.detector
            composition = (
                detector.joint.composition
                if self.route == "repeated"
                else detector.composition
            )
            if composition.predict(image).sum() == previous.sum():
                return previous
        return gap
