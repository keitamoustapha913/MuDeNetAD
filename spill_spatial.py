"""Measure whether a proposed edit removes or adds spatially unexpected material."""

import cv2 as cv
import numpy as np
import torch

from patch_context import neighborhood, reduce_image


@torch.no_grad()
def field(net, image):
    reduced = torch.from_numpy(reduce_image(image))
    h, w = reduced.shape[:2]
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    y, x = y.flatten(), x.flatten()
    patch = neighborhood(reduced[None], torch.zeros_like(y), y, x, net.offsets)
    return net.logit(patch, y, x).reshape(h, w).numpy()


def evidence(calibration, observed, region):
    """Compare mean logits on the same pixels across healthy photos."""
    if not region.any():
        return None
    h, w = observed.shape
    weights = cv.resize(region.astype("f"), (w, h), interpolation=cv.INTER_AREA)
    weights /= weights.sum()
    scores = np.einsum("nhw,hw->n", calibration, weights)
    value = float((observed * weights).sum())
    return [
        value,
        float(scores.mean()),
        float(scores.std()),
        int((scores < value).sum()),
        len(scores),
    ]


def prefer(prior, area, overlap, panel, mode="both"):
    """Require healthy removed material for shrinking, surprising additions for growing."""
    if not 0 <= overlap <= min(prior, area) or not panel:
        raise ValueError("Invalid comparison")
    if not overlap or prior == area:
        return False

    def unexpected(row):
        return row is not None and row[3] / row[4] >= 0.95

    votes = []
    for removed, added, common in panel:
        if prior > area:
            votes.append(not unexpected(removed))
        else:
            votes.append(unexpected(added))
    if mode == "both":
        return all(votes)
    if mode == "either":
        return any(votes)
    raise ValueError("Unknown policy")


def decide(prior, area, overlap, panel, minimum=0.75, context=True):
    """Only consider a local edit when the smaller warning is largely contained."""
    if not 0 <= minimum <= 1 or not 0 <= overlap <= min(prior, area):
        raise ValueError("Invalid overlap")
    if not overlap or prior == area or overlap < minimum * min(prior, area):
        return False
    return not context or prefer(prior, area, overlap, panel)


def measure(nets, banks, image, prior, region):
    zones = (prior & ~region, region & ~prior, region & prior)
    panel = []
    for net, bank in zip(nets, banks, strict=True):
        observed = field(net, image)
        panel.append([evidence(bank, observed, zone) for zone in zones])
    return panel


class SpatialReview:
    def __init__(self, nets, valid):
        self.nets = list(nets)
        self.banks = [np.stack([field(n, im) for im in valid]) for n in self.nets]

    def predict(self, image, prior, region, minimum=0.75):
        if region is None or not prior.any():
            return prior
        if (
            prior.shape != region.shape
            or prior.shape != image.shape[:2]
            or prior.dtype != bool
            or region.dtype != bool
        ):
            raise ValueError("Invalid masks")
        sizes = (int(prior.sum()), int(region.sum()), int((prior & region).sum()))
        if not decide(*sizes, None, minimum, False):
            return prior
        panel = measure(self.nets, self.banks, image, prior, region)
        return region if decide(*sizes, panel, minimum) else prior
