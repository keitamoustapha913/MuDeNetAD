"""Refine mobile scene predictions with normal patches, endpoints and spare motifs."""

from dataclasses import dataclass

from .endpoint_context import EndpointContext
from .mobile_completion import MobileCompletion
from .motif_surplus import MotifSurplus
from .patch_distribution import PatchPair


@dataclass
class MobileContext:
    prior: MobileCompletion
    logical: object
    patches: PatchPair | None
    ends: EndpointContext | None
    motifs: MotifSurplus | None

    @classmethod
    def learn(cls, train, val, seed=42):
        return cls.extend(MobileCompletion.learn(train, val, seed), train, val, seed)

    @classmethod
    def extend(cls, prior, train, val, seed):
        logic = prior.prior.prior.prior.logical
        if logic.route != "mobile":
            return cls(prior, logic, None, None, None)
        return cls(
            prior,
            logic,
            PatchPair.learn(train, val, seed),
            EndpointContext.learn(prior.attachment, val),
            MotifSurplus.learn(logic.base.types, val),
        )

    def masks(self, image):
        prior = self.prior.predict(image)
        logical = self.logical.predict(image)
        paired = self.patches.refine(image, prior) if self.patches else prior
        ends = self.ends.refine(image, paired, logical) if self.ends else paired
        final = self.motifs.refine(image, ends, logical) if self.motifs else ends
        return {
            "prior": prior,
            "logical": logical,
            "paired": paired,
            "ends": ends,
            "full": final,
        }

    def predict(self, image):
        return self.masks(image)["full"]
