"""Calibrate connected support relative to each patch's normal score range."""

import cv2 as cv
import numpy as np

from .masked_mosaic import scores, strengths


def components(field):
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    weight = np.bincount(labels.ravel(), weights=field.clip(0).ravel())
    weight[0] = 0
    return weight[labels]


class Support:
    def __init__(self, model, ref, val):
        self.model = model
        self.ref = ref
        normal = strengths(scores(model, val, ref))
        self.base = normal.mean(0)
        self.scale = normal.std(0).clamp_min(normal.std(0).median())
        self.scale = self.scale.clamp_min(0.0001)
        self.limits = {}
        for row in normal:
            for name, mass in self.regions(row):
                self.limits[name] = max(self.limits.get(name, 0.0), float(mass.max()))

    def regions(self, row):
        for kind, x in [("raw", row), ("standard", (row - self.base) / self.scale - 2)]:
            for channel, name in enumerate(("location", "relation")):
                yield kind + "_" + name, components(x[channel].numpy())

    def predict(self, x, shape):
        for row in strengths(scores(self.model, x, self.ref)):
            opts = {}
            for name, mass in self.regions(row):
                if mass.max() > self.limits[name]:
                    opts[name] = (
                        cv.resize(np.float32(mass > self.limits[name]), shape[::-1])
                        > 0.5
                    )
            for kind in ("raw", "standard"):
                parts = [v for n, v in opts.items() if n.startswith(kind + "_")]
                if parts:
                    opts[kind + "_either"] = np.logical_or.reduce(parts)
            yield opts
