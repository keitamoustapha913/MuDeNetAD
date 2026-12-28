"""Check coarse grid warnings against learned exterior and material evidence."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_exterior as exterior
from .site_enclosure import surprise


def openings(score, depth, radius):
    # A convex hull bridges long tears that a local closing can follow inward.
    inside = cv.morphologyEx(np.uint8(score <= 0), cv.MORPH_OPEN, np.ones((5, 5), "B"))
    contours = cv.findContours(inside, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours or not (depth == 0).any():
        return np.zeros(1), np.zeros_like(inside)
    hull = cv.convexHull(max(contours, key=cv.contourArea))
    filled = cv.fillConvexPoly(np.zeros_like(inside), hull, 1)
    distance = cv.distanceTransform(filled, cv.DIST_L2, 5)
    high = max(0, np.percentile(score[depth == 0], 5))
    n, labels, stats, _ = cv.connectedComponentsWithStats(
        np.uint8((score > 0) & (distance > radius * 0.3))
    )
    core = (score > high) & (distance > radius)
    weight = np.bincount(labels[core], minlength=n)
    weight[0] = 0
    reach = np.zeros(n)
    np.maximum.at(reach, labels[core], distance[core])
    return np.where(
        (weight > stats[:, 4] / 3) | (reach > 3 * radius), weight, 0
    ), labels


@dataclass
class GridEvidence:
    names = ("grid_material", "grid_exterior", "grid_opening")
    area: object
    outside: object
    limit: float

    @classmethod
    def learn(cls, area, outside, val):
        if area is None or outside is None or not len(val):
            return None
        limit = outside.radius**2
        for im in val:
            pair = exterior.signal(im, outside.model)
            if pair is None:
                return None
            limit = max(limit, openings(*pair, outside.radius)[0].max())
        return cls(area, outside, limit)

    def options(self, im, prior, base, patch, before_ring):
        # Keep independent replacements and missing-inventory warnings.
        if not np.array_equal(prior, before_ring) or np.array_equal(
            patch, self.area.inv.region
        ):
            return [prior] * len(self.names)
        pair = exterior.signal(im, self.outside.model)
        if pair is None:
            return [prior] * len(self.names)
        score, depth = pair
        radius = self.outside.radius
        material = local = prior
        if base.any() and (base & prior).any() and not (base & ~patch).any():
            material = prior & ~base
            rarity = surprise(im, self.area.hist)
            if rarity.max() > self.area.threshold:
                material |= prior & (rarity > self.area.threshold / 2)
            local = material | (prior & (score > 0) & (depth > radius / 2))
        weight, labels = openings(score, depth, radius)
        complete = local
        if weight.max() > self.limit:
            complete = local | (weight[labels] > self.limit)
        return [material, local, complete]
