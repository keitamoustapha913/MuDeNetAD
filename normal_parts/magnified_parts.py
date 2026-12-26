"""Teach the mobile inventory to recognize enlarged copies of its own parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .scale_match import ScaleMatch, templates
from .scale_transfer import ScaleTransfer, fit


def populations(compact):
    values = compact.models["normal"][1].ravel()
    if len(values) != len(compact.tiles):
        raise ValueError("Unpaired component appearances and inventory measurements")
    return [
        np.median(compact.tiles[group], axis=0).astype(np.uint8)
        for group in (values > 0, values <= 0)
        if group.any()
    ]


@dataclass
class MagnifiedParts:
    matcher: ScaleMatch
    limits: dict

    @classmethod
    def learn(cls, compact, train, val, seed):
        _, mask = cv.threshold(compact.template, 0, 1, cv.THRESH_OTSU)
        if mask.mean() > 0.5:
            mask = 1 - mask
        if mask.mean() < 0.05 or min(train.shape[1:3]) < 256:
            return None
        with torch.random.fork_rng(devices=[]):
            net = fit(train, (compact.tiles, mask), seed, 700)
        scale = ScaleTransfer(net, 0.0)
        matcher = ScaleMatch(scale, list(templates(populations(compact))), 0.0)
        if not matcher.bank:
            return None
        for name, images in (("limit", val), ("train_limit", train)):
            best = 0.0
            for image in images:
                for value, _, _ in matcher.proposals(image):
                    best = max(best, value)
            setattr(matcher, name, best)
        scale.limit = max(float(scale.fields(im)[1].max()) for im in val)
        return cls(
            matcher,
            {
                "validation": matcher.limit,
                "training": matcher.train_limit,
                "area": scale.limit,
            },
        )

    def masks(self, image):
        return {**self.matcher.masks(image), "area": self.matcher.scale.predict(image)}
