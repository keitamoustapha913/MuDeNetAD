"""Repair fragmented material masks and protect confirmed inventory changes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .chroma_context import ChromaContext
from .interior_memory import MemoryInspector


class Extent:
    def __init__(self, model):
        self.model = model
        self.limits = {"coverage": model.coverage.tolist()}

    def masks(self, image):
        masks = self.model.masks(image)
        if "local" not in masks:
            return masks
        local = masks["local"]
        labels = cv.resize(
            np.uint8(self.model.labels),
            image.shape[1::-1],
            interpolation=cv.INTER_NEAREST,
        )
        for j in np.unique(labels[local]):
            region = labels == j
            if (local & region).sum() <= 0.5 * region.sum():
                continue
            masks["majority"] = masks.get("majority", local) | region
            for w in (9, 25, 51):
                k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (w, w))
                closed = (
                    cv.morphologyEx(np.uint8(local & region), cv.MORPH_CLOSE, k) > 0
                )
                masks[str(w)] = masks.get(str(w), local) | (closed & region)
        return masks


@dataclass
class RepairInspector:
    prior: MemoryInspector
    extent: Extent | None = None
    color: ChromaContext | None = None
    enlarged: object = None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .outline_inspector import ShapeInspector

        prior = MemoryInspector.learn(train, val, seed)
        if prior.route == "material":
            return cls(prior, extent=Extent(prior.prior.model.origin))
        if prior.route == "mobile":
            shape = prior
            while not isinstance(shape, ShapeInspector):
                shape = shape.prior
            return cls(
                prior,
                color=ChromaContext.learn(train, val, seed),
                enlarged=shape.enlarged,
            )
        return cls(prior)

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.extent is not None and previous.any():
            masks = self.extent.masks(image)
            if "51" in masks and np.array_equal(previous, masks["local"]):
                return masks["51"]
        if self.color is not None:
            mask = self.color.masks(image).get("1.5_0.6_3")
            if mask is not None and mask.any():
                if (
                    self.enlarged is not None
                    and self.enlarged.matcher.masks(image)["extended"].any()
                ):
                    return previous
                return mask
        return previous
