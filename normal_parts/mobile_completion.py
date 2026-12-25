"""Combine a robust normal outline with learned attachment recovery."""

from dataclasses import dataclass

from .attachment_transfer import AttachmentTransfer
from .outline_distance import OutlineDistance
from .part_contrast import PartContrast


@dataclass
class MobileCompletion:
    prior: PartContrast
    outline: OutlineDistance | None
    attachment: AttachmentTransfer | None

    @classmethod
    def learn(cls, train, val, seed=42):
        return cls.extend(PartContrast.learn(train, val, seed), train, val, seed)

    @classmethod
    def extend(cls, prior, train, val, seed):
        logic = prior.prior.prior.logical
        if logic.route != "mobile":
            return cls(prior, None, None)
        return cls(
            prior,
            OutlineDistance.learn(train, val),
            AttachmentTransfer.learn(
                train, val, logic.detector, logic.base.types, seed, exclude=False
            ),
        )

    def masks(self, image):
        before = self.prior.predict(image)
        result = before
        if self.outline is not None:
            proposal = self.outline.masks(image)["depth"]
            if proposal.any():
                result = proposal
        outputs = {"prior": before, "outline": result, "full": result}
        if not result.any() and self.attachment is not None:
            extra = self.attachment.predict(image)
            if extra is not None:
                outputs["full"] = extra
        return outputs

    def predict(self, image):
        return self.masks(image)["full"]
