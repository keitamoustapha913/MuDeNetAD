"""Protect inventory warnings from a neural boundary trimming model."""

from dataclasses import dataclass

from .bounded_growth import enclosed
from .color_distance import SharedInspector
from .edge_quality import learn, proposals
from .opening_inspector import OpeningInspector
from .outline_edges import refine
from .separate_body import BodyAwareComposition
from .spatial_tip import find_stage


@dataclass
class TrimInspector(OpeningInspector):
    inventory: object
    quality: object

    @classmethod
    def learn(cls, train, val, seed):
        base = OpeningInspector.learn(train, val, seed)
        if base.route != "mobile":
            return cls(base.prior, base.opening, None, None)
        shared = find_stage(base.prior, SharedInspector)
        stage = find_stage(shared.detector, BodyAwareComposition)
        if stage is None:
            return cls(base.prior, base.opening, None, None)
        return cls(
            base.prior,
            base.opening,
            stage.joint.composition,
            learn(train, seed, trim=True),
        )

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.route != "mobile":
            return previous
        if not previous.any():
            if self.opening is None:
                return previous
            return self.opening.masks(image).get("majority_max", previous)
        grown = enclosed(previous, refine(image, previous, 7), 7)
        if self.inventory is None or self.inventory.predict(image).any():
            return grown
        trimmed = proposals(self.quality, image, previous, 3, trim=True)[0.75]
        return trimmed | (grown & ~previous)
