"""Fit normal end positions on the existing mobile composition detector."""

from dataclasses import dataclass

import numpy as np

from .color_distance import SharedInspector
from .outline_extension import ExtendedInspector
from .separate_body import BodyAwareComposition
from .tip_memory import TipMemory


def find_stage(model, kind):
    while model is not None and not isinstance(model, kind):
        model = getattr(model, "prior", None)
    return model


@dataclass
class SpatialTip:
    prior: ExtendedInspector

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = ExtendedInspector.learn(train, val, seed)
        if prior.route == "mobile":
            shared = find_stage(prior, SharedInspector)
            stage = find_stage(shared.detector, BodyAwareComposition)
            if stage is not None and stage.validator is not None:
                detector = stage.joint.composition.model.detector
                rows = np.stack([np.column_stack(detector.locate(im)) for im in train])
                stage.tip = TipMemory.learn(train, rows, stage.validator)
        return cls(prior)

    def predict(self, image):
        return self.prior.predict(image)
