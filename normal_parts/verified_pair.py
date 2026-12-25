"""Recheck only length and endpoint alarms while preserving other detections."""

from dataclasses import dataclass

import numpy as np

from .mobile_context import MobileContext
from .pair_confirmation import PairConfirmation, decide
from .spare_context import SpareContext


@dataclass
class VerifiedPair:
    prior: SpareContext
    check: PairConfirmation | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = SpareContext.learn(train, val, seed)
        predictor = prior.prior.prior.predictor
        if not isinstance(predictor, MobileContext):
            return cls(prior)
        logic = predictor.logical
        rows = [np.column_stack(logic.detector.locate(im)) for im in train]
        return cls(prior, PairConfirmation.learn(logic.base.length, train, rows, seed))

    def predict(self, image, *, record=None):
        prior = self.prior.predict(image)
        if self.check is None:
            return prior
        predictor = self.prior.prior.prior.predictor
        row = np.column_stack(predictor.logical.detector.locate(image))
        flags, candidate = self.check.inspect(image, row)
        marked = bool(prior.any())
        matched = False
        if marked:
            length = self.check.length.masks(image, row).get("length")
            matched = bool(length is not None and np.array_equal(prior, length))
            if not matched and predictor.ends is not None:
                matched = np.array_equal(prior, predictor.ends.masks(image)["context"])
        action = decide(flags, marked, matched, candidate.any())
        if record is not None:
            record.update(flags=flags, matched=matched, candidate=candidate)
        if action == "remove":
            return np.zeros_like(prior)
        return candidate if action == "add" else prior
