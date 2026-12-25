"""Look for spare motifs after accounting for the learned normal population."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .moving_types import classify, embed
from .patch_break import patches


def locate(gray, template, count):
    field = cv.matchTemplate(gray, template, cv.TM_CCOEFF_NORMED)
    points = []
    for _ in range(count):
        _, v, _, (x, y) = cv.minMaxLoc(field)
        points.append([x + 23.5, y + 23.5, v])
        cv.circle(field, (x, y), 33, -1, -1)
    return np.array(points)


def scan(gray, template, points, widths):
    best = (-np.inf, None, None)
    for width in widths:
        tile = cv.resize(template, (width, width))
        field = cv.matchTemplate(gray, tile, cv.TM_CCOEFF_NORMED)
        center = (width - 1) / 2
        for x, y, _ in points:
            cv.circle(
                field,
                (round(x - center), round(y - center)),
                round((width + 48) * 0.35),
                -1,
                -1,
            )
        _, score, _, (x, y) = cv.minMaxLoc(field)
        if score > best[0]:
            best = (score, (x + center, y + center), width)
    return best


def footprint(shape, template, point, width):
    mask = cv.threshold(template, 0, 1, cv.THRESH_OTSU)[1]
    mask = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    scale = width / 48
    mat = np.float32(
        [[scale, 0, point[0] - 23.5 * scale], [0, scale, point[1] - 23.5 * scale]]
    )
    return cv.warpAffine(mask.astype("f"), mat, shape[::-1]) > 0.5


@dataclass
class MotifSurplus:
    types: object
    limits: dict
    distance: float

    def inspect(self, image):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        points = locate(gray, self.types.template, self.types.search.count)
        raw = patches([image], [points], spare=False)
        x = embed(raw[:, :, 8:-8, 8:-8], len(points))
        labels = classify(self.types.kinds, x)[0][0]
        distance = (
            torch.cdist(x.flatten(0, 1).flatten(1), self.types.examples).min(1).values
        )
        proposals = {
            k: scan(gray, self.types.template, points, widths)
            for k, widths in [("fixed", [48]), ("larger", [54, 60, 66, 72, 78, 84])]
        }
        return proposals, labels, float(distance.max())

    @classmethod
    def learn(cls, types, val):
        if types is None:
            return None
        model = cls(types, {}, 0.0)
        for image in val:
            proposals, _, distance = model.inspect(image)
            model.distance = max(model.distance, distance)
            for k, (score, _, _) in proposals.items():
                model.limits[k] = max(model.limits.get(k, 0.0), score)
        return model

    def masks(self, image):
        proposals, labels, distance = self.inspect(image)
        blank = np.zeros(image.shape[:2], bool)
        masks = dict.fromkeys(("fixed", "larger", "verified"), blank)
        if not np.array_equal(
            np.bincount(labels, minlength=len(self.types.expected)), self.types.expected
        ):
            return masks
        for key, (score, point, width) in proposals.items():
            if score <= self.limits[key]:
                continue
            mask = footprint(blank.shape, self.types.template, point, width)
            masks[key] = mask
            tile = cv.getRectSubPix(
                cv.cvtColor(image, cv.COLOR_BGR2GRAY), (width, width), point
            )
            x = embed(cv.resize(tile, (48, 48)), 1)
            unusual = (
                torch.cdist(x.flatten(0, 1).flatten(1), self.types.examples)
                .min()
                .item()
            )
            if unusual > self.distance and distance <= self.distance:
                masks["verified"] = mask
        return masks

    def refine(self, image, prior, logical):
        if logical.any() or not prior.any():
            return prior
        fixed = self.masks(image)["fixed"]
        return fixed if prefer_fixed(prior.sum(), logical.any(), fixed.sum()) else prior


def prefer_fixed(prior, logical, proposed):
    """Only narrow a broad non-inventory alarm to a spare normal-scale motif."""
    return not logical and 0 < proposed < prior
