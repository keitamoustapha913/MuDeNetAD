"""Refine localized color damage while preserving separate additional objects."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_bulk as previous
from .shared_fragments import contrast
from .shared_pigment import Detail


def nearby(prior, typical, radius):
    if not 0.5 * typical <= prior.sum() <= 2 * typical:
        return prior
    _, labels, stats, _ = cv.connectedComponentsWithStats(prior.astype("B"))
    main = 1 + stats[1:, 4].argmax()
    if stats[main, 4] < 0.5 * typical:
        return prior
    side = 2 * radius - 1
    near = cv.dilate((labels == main).astype("B"), np.ones((side, side), "B"))
    return prior & np.isin(labels, np.unique(labels[near > 0]))


@dataclass
class Surface:
    bulk: previous.Bulk
    boxes: list
    detail: Detail

    def options(self, image, prior):
        typical = self.bulk.typical
        local = nearby(prior, typical, self.bulk.radius)
        out = {
            "prior": prior,
            "nearby": local,
            "unrestricted": local,
            "complete": local,
        }
        if not 0.05 * typical < local.sum() < 1.5 * typical:
            return out
        masks = dict(self.detail.options(image))
        if "network" not in masks:
            return out
        color = masks["network"]
        if (
            color & local
        ).sum() <= 0.95 * color.sum() or color.sum() <= 0.3 * local.sum():
            return out
        rim = cv.dilate(color.astype("B"), np.ones((3, 3), "B")) > 0
        out["unrestricted"] = color | (masks["raw"] & rim)
        box = max(self.boxes, key=lambda b: local[b].sum())
        remaining = (contrast(image[box]) > self.bulk.threshold) & ~local[box]
        if remaining.sum() < 0.5 * typical or (
            np.array_equal(color, local) and color.sum() > 0.1 * typical
        ):
            out["complete"] = out["unrestricted"]
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    surface: Surface | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        if base.bulk is None:
            return cls(base, None)
        current = base
        while not isinstance(getattr(current, "detail", None), Detail):
            current = getattr(current, "base", None)
            if current is None:
                raise ValueError("Missing color model")
        return cls(
            base, Surface(base.bulk, base.base.material.model.boxes, current.detail)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.surface is None
            else self.surface.options(image, prior)["complete"]
        )
