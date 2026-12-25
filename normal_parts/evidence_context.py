"""Combine independent color and outline evidence on mobile predictions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .contour_context import ContourContext
from .local_depth import LocalDepth, constrain
from .outline_distance import gray


def localized_color(mask, support):
    """Retain a majority component if the other proposal has no color evidence."""
    if not (mask & support).any():
        return None
    _, labels = cv.connectedComponents(np.uint8(mask))
    region = np.isin(labels, np.unique(labels[support & mask]))
    if not mask.sum() / 2 < region.sum() < mask.sum():
        return None
    return (
        cv.dilate(np.uint8(region), cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
        > 0
    )


@dataclass
class EvidenceContext:
    prior: ContourContext
    local: LocalDepth | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = ContourContext.learn(train, val, seed)
        if prior.net is None:
            return cls(prior)
        mobile = prior.prior.prior.prior.prior.predictor
        return cls(prior, LocalDepth.learn(mobile.prior.outline, train, val))

    def masks(self, image):
        previous = self.prior.masks(image)
        if self.local is None:
            return {"prior": previous.get("combined", previous["prior"])}
        mask = previous["prior"]
        before = previous["combined"]
        surface = self.prior.prior.prior.prior
        proposals = self.local.masks(image)
        result = {"prior": before}
        for name in ("raw", "scaled", "joint", "grow7"):
            result[name] = before if before.any() else proposals[name]
        refined = before
        if before.any() and (before & proposals["joint"]).sum() > 0.2 * before.sum():
            outline = self.local.outline
            estimate = outline.estimate(image)
            # Retain negative distances outside the inferred normal boundary.
            field = np.where(
                gray(image) <= outline.threshold, estimate, np.minimum(estimate, 0)
            )
            refined = constrain(field, before)
        result["trim"] = refined
        result["shape"] = refined if before.any() else proposals["grow7"]
        result["supported"] = result["shape"]
        result["full"] = result["shape"]
        if mask.any():
            support = surface.support.predict(image)
            if np.array_equal(mask, support):
                confirmation = surface.color.masks(image, support)["supported"]
                if not confirmation.any():
                    result["supported"] = result["full"] = np.zeros_like(mask)
            proposal = localized_color(mask, support)
            if proposal is not None:
                result["full"] = proposal
        return result

    def predict(self, image):
        outputs = self.masks(image)
        return outputs.get("full", outputs["prior"])
