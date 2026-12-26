"""Use recurring intact shapes to localize replacement objects and lost material."""

from dataclasses import dataclass

from .color_distance import SharedInspector
from .connection_inspector import ConnectionInspector
from .shape_remainder import Remainder
from .tinted_shape import TintedShape


@dataclass
class SilhouetteInspector:
    prior: ConnectionInspector
    tint: TintedShape | None = None
    remainder: Remainder | None = None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = ConnectionInspector.learn(train, val, seed)
        if prior.route != "repeated":
            return cls(prior)
        shared = prior
        while not isinstance(shared, SharedInspector):
            shared = shared.prior
        detector = shared.detector
        table = detector.joint.composition.model.mass.table
        tint = TintedShape.learn(train, val, table, detector.color)
        if tint is None:
            return cls(prior)
        return cls(prior, tint, Remainder.learn(train, val, table, tint))

    def predict(self, image):
        for model, key in (
            (self.tint, "distinct_0.6_0.1"),
            (self.remainder, "0.5_deep"),
        ):
            if model is not None:
                mask = model.masks(image).get(key)
                if mask is not None:
                    return mask
        return self.prior.predict(image)
