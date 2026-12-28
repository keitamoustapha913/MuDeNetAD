"""Measure excess extent relative to the closest learned support size."""

from dataclasses import dataclass

import numpy as np

from .bridge import ends


def excess(heights, height):
    return float(height - heights[np.argmin(abs(heights - height))])


@dataclass
class Expansion:
    limit: float

    @classmethod
    def learn(cls, bridge, train):
        offsets = []
        for image in train:
            boxes = ends(bridge.orient(image), bridge.cut, bridge.response)
            if len(boxes) == 2:
                offsets.extend(excess(bridge.heights, t[3]) for t in boxes)
        return cls(max(0, max(offsets))) if offsets else None

    def predict(self, bridge, image, prior):
        if prior.any():
            return prior
        im = bridge.orient(image)
        boxes = ends(im, bridge.cut, bridge.response)
        if len(boxes) != 2:
            return prior
        out = np.zeros(im.shape[:2], bool)
        for side, (x, y, w, h) in enumerate(boxes):
            if excess(bridge.heights, h) <= self.limit:
                continue
            left = x if side else x + w - bridge.depth
            top = y - round(bridge.width / 2)
            out[
                max(0, top) : top + h + round(bridge.width),
                max(0, left) : left + bridge.depth,
            ] = True
        return out.T if bridge.axis else out
