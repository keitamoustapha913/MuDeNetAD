"""Refine existing mobile warnings using connected color and learned support."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .linked_count import LinkedCount
from .prompt_outline import bank, learn


def segment(net, image, mask):
    area = int(mask.sum())
    if not area or area > mask.size * 0.05:
        return None
    y, x = np.where(mask)
    side = round(np.sqrt(area) * 4)
    if max(np.ptp(x), np.ptp(y)) >= side:
        return None
    scale = 80 / side
    matrix = np.float32(
        [[scale, 0, 39.5 - scale * x.mean()], [0, scale, 39.5 - scale * y.mean()]]
    )
    tile = cv.warpAffine(
        np.dstack((image, np.uint8(mask) * 255)),
        matrix,
        (80, 80),
        borderMode=cv.BORDER_REFLECT,
    )
    views = np.stack([np.rot90(tile, i) for i in range(4)])
    with torch.no_grad():
        raw = net(torch.from_numpy(views)).sigmoid().numpy()
    mean = np.mean([np.rot90(r, -i) for i, r in enumerate(raw)], axis=0)
    full = cv.warpAffine(
        cv.resize(mean, (80, 80)),
        matrix,
        image.shape[1::-1],
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
    )
    return full


def extend(mask, support, proposed):
    if not (mask & support).any():
        return mask
    _, labels = cv.connectedComponents(np.uint8(support & proposed))
    keep = np.unique(labels[mask])
    return mask | np.isin(labels, keep[keep != 0])


def expand(mask, supports, probability, threshold=0.5):
    fine = supports.get("0_1_0.25")
    middle = supports.get("1_1_0.25")
    result = mask if fine is None else extend(mask, fine, fine)
    if probability is not None and middle is not None:
        result = extend(result, middle, probability > threshold)
    return result


@dataclass
class OutlineExtension:
    color: object
    network: object

    @classmethod
    def fit(cls, train, color, seed):
        if color is None:
            return None
        tiles = bank(train)
        if not tiles:
            return None
        with torch.random.fork_rng(devices=[]):
            return cls(color, learn(tiles, seed))

    def refine(self, image, mask):
        if not mask.any():
            return mask
        supports = self.color.masks(image)
        if not supports:
            return mask
        probability = segment(self.network, image, mask)
        return expand(mask, supports, probability, 0.75)


@dataclass
class ExtendedInspector:
    prior: LinkedCount
    extension: OutlineExtension | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = LinkedCount.learn(train, val, seed)
        return cls(prior, OutlineExtension.fit(train, prior.prior.color, seed))

    def predict(self, image):
        mask = self.prior.predict(image)
        return mask if self.extension is None else self.extension.refine(image, mask)
