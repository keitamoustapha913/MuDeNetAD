"""Learn expected empty regions inside aligned normal part prototypes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .moving_types import classify, embed
from .patch_break import align, patches


def extract(types, image):
    points = types.locate(types.search, types.center, image)
    tiles, deltas = align(patches([image], [points]), types.template)
    labels = classify(types.kinds, embed(tiles, len(tiles)))[0][0]
    return tiles, labels, points[:-1, :2] + deltas


def enclosed(template):
    _, foreground = cv.threshold(template, 0, 1, cv.THRESH_OTSU)
    _, labels = cv.connectedComponents(1 - foreground)
    edge = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return (labels > 0) & ~np.isin(labels, edge)


def measurements(tile, mask):
    depth = cv.distanceTransform(np.uint8(mask), cv.DIST_L2, 5)
    core = depth > 0.4 * depth.max()
    detail = cv.absdiff(tile, cv.GaussianBlur(tile, (9, 9), 2))
    z = tile[core].astype("f")
    return {
        "brightness": float(z.mean()),
        "spread": float(z.std()),
        "texture": float(detail[core].mean()),
    }


@dataclass
class CompactInterior:
    types: object
    holes: list
    limits: dict

    def inspect(self, image):
        tiles, labels, centers = extract(self.types, image)
        for tile, label, center in zip(tiles, labels, centers, strict=True):
            hole = self.holes[label]
            if hole.any():
                yield measurements(tile, hole), hole, center

    @classmethod
    def learn(cls, types, train, val):
        if types is None:
            return None
        holes = [enclosed(t) for t in types.prototypes]
        if not any(h.any() for h in holes):
            return None
        model = cls(types, holes, {})
        for split in (train, val):
            for image in split:
                for values, _, _ in model.inspect(image):
                    for key, v in values.items():
                        model.limits[key] = max(model.limits.get(key, 0.0), v)
        return model if model.limits else None

    def masks(self, image):
        blank = np.zeros(image.shape[:2], bool)
        results = dict.fromkeys((*self.limits, "joint"), blank)
        for values, hole, (x, y) in self.inspect(image):
            active = [key for key, v in values.items() if v > self.limits[key]]
            if not active:
                continue
            matrix = np.float32([[1, 0, x - 23.5], [0, 1, y - 23.5]])
            mask = cv.warpAffine(hole.astype("f"), matrix, blank.shape[::-1]) > 0.5
            if len(active) >= 2:
                active.append("joint")
            for key in active:
                results[key] = results[key] | mask
        return results
