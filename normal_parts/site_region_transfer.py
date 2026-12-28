"""Narrow a region warning when another learned material occupies only part of it."""

import cv2 as cv
import numpy as np
import torch

from .repeatable import features


@torch.no_grad()
def probabilities(model, im):
    net, mean, std = model
    return net((torch.from_numpy(features(im)) - mean) / std).softmax(-1).numpy()


def largest(change, mask):
    active = (change > 0.5) & mask
    n, labels, stats, _ = cv.connectedComponentsWithStats(active.astype("uint8"))
    if n == 1:
        return active
    return labels == 1 + stats[1:, cv.CC_STAT_AREA].argmax()


def spread(change, mask):
    return (change[mask] > 0.3).mean()


def full(mask, shape):
    return (
        cv.resize(mask.astype("uint8"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    )


class Transfer:
    names = ("transfer", "retained", "compact")

    def __init__(self, region, train, val):
        self.model = region.model
        self.masks = [part.mask for part in region.box.groups["learned"]]
        bank = np.stack([probabilities(self.model, im) for im in train])
        self.mean = bank.mean(0)
        self.limit = np.zeros(len(self.masks), int)
        self.scatter = np.zeros(len(self.masks))
        for group in (bank, (probabilities(self.model, im) for im in val)):
            for p in group:
                for i in range(len(self.masks)):
                    change = self.change(p, i)
                    mask = self.masks[i]
                    self.limit[i] = max(self.limit[i], largest(change, mask).sum())
                    self.scatter[i] = max(self.scatter[i], spread(change, mask))

    def change(self, p, i):
        # Exclude the region's own material and the background class.
        delta = p[:, :, :-1] - self.mean[:, :, :-1]
        delta[:, :, i] = 0
        return cv.blur(delta.max(2), (7, 7))

    def options(self, im, prior):
        for i, mask in enumerate(self.masks):
            if not np.array_equal(prior, full(mask, prior.shape)):
                continue
            p = probabilities(self.model, im)
            change = self.change(p, i)
            patch = largest(change, mask)
            rest = mask & ~patch
            if patch.sum() <= self.limit[i] or not rest.any():
                break
            narrowed = full(patch, prior.shape)
            retained = narrowed if p[rest, i].mean() > 0.5 else prior
            compact = (
                patch.sum() < rest.sum() and spread(change, rest) <= self.scatter[i]
            )
            return [narrowed, retained, retained if compact else prior]
        return [prior] * len(self.names)
