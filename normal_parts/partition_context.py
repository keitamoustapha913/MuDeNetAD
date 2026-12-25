"""Refine broad predictions only when a repeatable partition was discovered."""

from dataclasses import dataclass

from .agreement_calibration import AgreementContext
from .partition_seam import PartitionDetector


def replace_area(current, candidate, unit):
    return 0 < candidate < current and current > 2 * unit


@dataclass
class PartitionContext:
    prior: AgreementContext
    parts: PartitionDetector | None

    @classmethod
    def learn(cls, train, val, seed=42):
        return cls(
            AgreementContext.learn(train, val, seed),
            PartitionDetector.learn(train, val, seed),
        )

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.parts is None or not previous.any():
            return previous
        unit = self.parts.material.evidence["mass_fraction"] * previous.size
        proposed = self.parts.predict(image)
        return (
            proposed if replace_area(previous.sum(), proposed.sum(), unit) else previous
        )
