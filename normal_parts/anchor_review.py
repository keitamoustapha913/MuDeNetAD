"""Recheck unexplained bodies even if every landmark passed its confidence check."""

from dataclasses import dataclass

from .axis_review import AxisReview
from .color_distance import SharedInspector
from .separate_body import BodyAwareComposition
from .spatial_tip import find_stage


def accept(area, limit, prior_size, tip_size, shared):
    return area > limit and prior_size < tip_size and shared == 0


@dataclass
class AnchorReview:
    prior: AxisReview
    stage: BodyAwareComposition | None
    limit: float

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = AxisReview.learn(train, val, seed)
        if prior.route != "mobile":
            return cls(prior, None, 0.0)
        shared = find_stage(prior, SharedInspector)
        stage = find_stage(shared.detector, BodyAwareComposition)
        if stage is None or stage.validator is None or stage.tip is None:
            return cls(prior, None, 0.0)
        detector = stage.joint.composition.model.detector
        limit = max(
            stage.validator.measure(im, detector.locate(im)[0][:-1])[0] for im in val
        )
        return cls(prior, stage, limit)

    def predict(self, image):
        prior = self.prior.predict(image)
        return self.review(image, prior)

    def review(self, image, prior):
        if self.stage is None:
            return prior
        inventory = self.stage.joint.composition.model
        points, _ = inventory.detector.locate(image)
        area, ends = self.stage.validator.measure(image, points[:-1])
        if ends is None or area <= self.limit:
            return prior
        tip = self.stage.tip.masks(image, ends)["hull"]
        if accept(area, self.limit, prior.sum(), tip.sum(), (tip & prior).sum()):
            return tip
        return prior
