"""Recognize size changes relative to the learned outer matching template."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import data
from . import site_radial_review as radial
from . import site_ring_scale as scale
from .peak_set import Population

POLICIES = ("local_color", "radius_only", "larger", "both_sizes")


def radius(template):
    y, x = np.indices(template.shape) - len(template) // 2
    r = np.rint(np.hypot(y, x)).astype(int)
    profile = [template[r == i].mean() for i in range(len(template) // 2 + 1)]
    return int(np.argmax(profile))


def expanded(shape, points, views, inner, indices, unit):
    if not len(indices):
        return None
    mask = np.zeros(shape, bool)
    for i in indices:
        mask |= scale.outline(shape, points[i, 1:], views[i], inner[i], unit)
    return mask


@dataclass
class SizeReview:
    larger: scale.RingScale
    smaller: object
    confidence: float
    typical: float
    maximum: float
    cutoff: float

    @classmethod
    def fit(cls, reference, root, seed):
        r = radius(reference.template)
        if r < 2:
            return None
        k = reference.count
        pop = Population(r, k, 0, 0)
        train = sorted(root.glob("train/good/*.png"))[::4]
        val = sorted(root.glob("validation/good/*.png"))
        if not train or not val:
            return None
        bank = np.stack([scale.sample(data.read(p), pop, False)[1] for p in train])
        valid = np.stack([scale.sample(data.read(p), pop, True)[1] for p in val])
        strength, inner = scale.edgestats(valid)
        floor = np.percentile(strength[:, :k], 5)
        if floor <= 0:
            return None
        eligible = strength >= floor
        large = scale.holefit(bank, k, seed)
        small = scale.holefit(bank, k, seed, shrink=True)

        def limit(net):
            return scale.holepred(net, valid)[eligible].max(initial=0)

        return cls(
            scale.RingScale(pop, large, floor, limit(large)),
            small,
            np.median(strength[:, :k]),
            np.median(inner[:, :k]),
            inner[eligible].max(),
            limit(small),
        )

    def predict(self, image):
        pop = self.larger.pop
        points, views = scale.sample(image, pop, True)
        strength, inner = scale.edgestats(views)
        direct = expanded(
            image.shape[:2],
            points,
            views,
            inner,
            np.flatnonzero((strength >= self.larger.strength) & (inner > self.maximum)),
            2 * pop.radius,
        )
        _, large = self.larger.review(np.zeros(image.shape[:2], bool), points, views)
        if large.any():
            return direct, large, large
        score = scale.holepred(self.smaller, views)
        keep = (
            (strength >= self.confidence)
            & (inner < self.typical)
            & (score > self.cutoff)
        )
        if not keep.any():
            return direct, None, None
        i = np.argmax(np.where(keep, score, -np.inf))
        x, y = points[i, 1:]
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        extent = 3 * pop.radius
        profile = radial.radial(gray, x, y, extent).mean(1)
        return (
            direct,
            None,
            radial.band(gray.shape, x, y, extent, profile, adaptive=True),
        )

    def inspect(self, paths):
        return (self.predict(data.read(path)) for path in paths)
