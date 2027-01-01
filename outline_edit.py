"""Propose a second outline from spatially calibrated neural patch scores."""

import cv2 as cv
import numpy as np

from outline_correspondence import matches
from patch_context import PatchContext, reduce_image
from spill_spatial import field


def connected(excess, prior):
    if not prior.any():
        return None
    mask = cv.resize(excess, prior.shape[::-1]) > 0
    _, labels = cv.connectedComponents(mask.astype("B"))
    votes = np.bincount(labels[prior])
    if len(votes) < 2:
        return None
    return labels == (1 + votes[1:].argmax())


class PatchOutline:
    def __init__(self, train, valid, seed):
        self.net = PatchContext(np.stack([reduce_image(im) for im in train]), seed)
        bank = np.stack([field(self.net, im) for im in valid])
        self.cut = np.quantile(bank, 0.99, axis=0).astype("f")

    def propose(self, image, prior):
        return (
            connected(field(self.net, image) - self.cut, prior) if prior.any() else None
        )


def options(net, prior, region):
    if prior.shape != region.shape or prior.dtype != bool or region.dtype != bool:
        raise ValueError("Invalid masks")
    a, b, h = int(prior.sum()), int(region.sum()), int((prior & region).sum())
    if not h:
        return {}
    answer = {"all": region}
    if h >= 0.75 * min(a, b):
        answer["fixed"] = region
    if matches(net, [(a, b, h)])[0]:
        answer.update(match=region, trim=region & prior, grow=region | prior)
    return answer


def boundary_edits(net, image, prior, region):
    """Compare local membership alone and corrections supported by the second mask."""
    from boundary_affinity import proposals

    if not prior.any():
        return {}
    corrections = proposals(net, image, prior, methods=("strict", "both"))
    result = {}
    for key, mask in corrections.items():
        result[key] = mask
        if region is not None:
            voted = np.where(mask == region, mask, prior)
            result[key + "_vote"] = voted if voted.any() else prior
    return result


def refine(matcher, patch, boundary, image, prior, require_match=True):
    """Apply conservative boundary edits supported by a second local prediction."""
    if not prior.any():
        return prior
    region = patch.propose(image, prior)
    if region is None or (
        require_match and "match" not in options(matcher, prior, region)
    ):
        return prior
    return boundary_edits(boundary, image, prior, region)["strict_vote"]
