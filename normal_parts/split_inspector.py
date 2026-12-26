"""Extend a connected warning with surface predictions from learned landmark views."""

import cv2 as cv
import numpy as np

from .surface_split import SurfaceSplit


def expand(prior, masks, *, fallback=True):
    if len(masks) != 3 or any(m.shape != prior.shape or m.dtype != bool for m in masks):
        raise ValueError("Need three aligned binary proposals")
    if not all(m.any() for m in masks):
        return prior
    votes = np.sum(masks, axis=0)
    _, labels = cv.connectedComponents(np.uint8(votes >= 2))
    if prior.any():
        ids = np.unique(labels[prior])
    elif fallback:
        ids = np.unique(labels[votes == 3])
    else:
        return prior
    return prior | np.isin(labels, ids[ids != 0])


def capacity(radius):
    # Match the field of view used by surface_relief.crops.
    return max(4, round(radius) * 2) ** 2


class SplitInspector:
    def __init__(self, prior, models):
        self.prior = prior
        self.route = prior.route
        self.models = models

    @classmethod
    def learn(cls, train, val, seed, *, surface_seeds=(42, 7, 13)):
        from .branch_vote import BranchInspector

        prior = BranchInspector.learn(train, val, seed)
        models = []
        if prior.route == "material":
            if len(surface_seeds) != 3 or len(set(surface_seeds)) != 3:
                raise ValueError("Need three independent surface starts")
            for start in surface_seeds:
                models.append(SurfaceSplit.learn(train, val, start))
        return cls(prior, models)

    def predict(self, image):
        prior = self.prior.predict(image)
        if not self.models:
            return prior
        limit = min(capacity(m.radius) for m in self.models)
        if prior.sum() > limit:
            return prior
        proposals = []
        for model in self.models:
            mask = model.masks(image).get("max")
            if mask is None:
                return prior
            proposals.append(mask)
        result = expand(prior, proposals)
        return result if result.sum() <= limit else prior
