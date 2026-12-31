"""Look for overlooked defects by evaluating neural context throughout an empty scene."""

import cv2 as cv
import numpy as np
import torch

from local_outline import LocalOutline
from patch_context import PatchContext, neighborhood, reduce_image


@torch.no_grad()
def dense_scores(net, image):
    bank = torch.as_tensor(image)[None]
    h, w = image.shape[:2]
    values = []
    for index in torch.arange(h * w).split(2048):
        y, x = index // w, index % w
        patch = neighborhood(bank, torch.zeros_like(y), y, x, net.offsets)
        values.append(net.logit(patch, y, x))
    return torch.cat(values).reshape(h, w).numpy()


def ratios(fields):
    """Return holdout-normalized maps and a scale map for future images."""
    nearby = np.stack([cv.dilate(z, np.ones((5, 5), "uint8")) for z in fields])
    second, first = np.partition(nearby, -2, axis=0)[-2:]
    return fields / (20 + np.where(nearby == first, second, first)), 20 + first


def evidence(local, neural):
    return {"local": local, "context": neural, "joint": np.sqrt(local * neural)}


def region(field, shape):
    peak = np.unravel_index(field.argmax(), field.shape)
    if field[peak] <= 0:
        return np.zeros(shape, bool)
    support = field > field[peak] * 0.2
    _, labels = cv.connectedComponents(support.astype("uint8"))
    return (
        cv.resize(np.where(labels == labels[peak], field, 0), shape[::-1])
        > field[peak] * 0.2
    )


class DenseRescue:
    def __init__(self, train, valid):
        self.local = LocalOutline(train, valid)
        bank = np.stack([reduce_image(im) for im in train])
        self.networks = [PatchContext(bank, seed) for seed in [42, 7]]
        raw = [self.raw(im) for im in valid]
        local, self.local_scale = ratios(np.stack([v[0] for v in raw]))
        neural, self.neural_scale = ratios(np.stack([v[1] for v in raw]))
        self.limits = {k: float(v.max()) for k, v in evidence(local, neural).items()}

    def raw(self, image):
        small = reduce_image(image)
        logits = np.minimum.reduce([dense_scores(net, small) for net in self.networks])
        # Suppress isolated high responses before spatial calibration.
        neural = cv.GaussianBlur(np.logaddexp(logits, 0) ** 2, (3, 3), 0.75)
        return self.local.field(image), neural

    def fields(self, image):
        local, neural = self.raw(image)
        return evidence(local / self.local_scale, neural / self.neural_scale)

    def review(self, image, base):
        if base.any():
            return base
        joint = self.fields(image)["joint"]
        return region(joint, base.shape) if joint.max() > self.limits["joint"] else base
