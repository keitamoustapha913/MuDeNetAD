"""Combine registered surface observations with the learned partial context."""

from dataclasses import dataclass

import numpy as np
import torch

from localization_metrics import BIN

from .landmark_inventory import LandmarkInventory
from .landmark_motion import learn_variant_detector
from .region_context import RegionContext
from .region_evidence import RegionEvidence


def combine(prior, registered, recovered):
    """Compare fallback orders and restrict a large mask when both views agree."""
    fallback = prior if prior.any() else recovered
    preferred = recovered if recovered.any() else prior
    overlap = prior & recovered
    consensus = overlap if overlap.any() else preferred
    return {
        "prior": prior,
        "registered": registered,
        "recovered": recovered,
        "fallback": fallback,
        "preferred": preferred,
        "consensus": consensus,
    }


@dataclass
class VariantScan:
    prior: RegionContext
    variant: object | None
    evidence: RegionEvidence | None

    @property
    def scan(self):
        return self.prior.scan

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = RegionContext.learn(train, val, seed)
        scan = prior.scan
        if scan.partial is None:
            return cls(prior, None, None)
        inventory = LandmarkInventory.learn(scan.detector, val)
        if inventory is None or not inventory.fixed:
            return cls(prior, None, None)
        with torch.random.fork_rng(devices=[]):
            variant = learn_variant_detector(inventory, train, seed, rank_frames=True)
            if variant is None:
                return cls(prior, None, None)
            variant.calibrate(val)
            evidence = RegionEvidence.learn(variant, train, val, seed)
        return cls(prior, variant, evidence)

    def evaluate(self, image):
        prior = self.prior.predict(image)
        if self.variant is None:
            return combine(prior, prior, prior), []
        score, events = self.variant.predict(image)
        registered = np.rint(score * 255) >= BIN
        recovered = registered
        if not events and not registered.any() and self.evidence is not None:
            mask = self.evidence.predict(self.variant, image)
            if mask is not None:
                recovered = mask
        return combine(prior, registered, recovered), events

    def predict(self, image):
        return self.evaluate(image)[0]["recovered"]
