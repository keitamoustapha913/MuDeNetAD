"""Review whole-part alerts only when both the span and paired measurements agree."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import (
    reciprocal,
    reciprocal_scale,
    reciprocal_section,
    reciprocal_tilt,
    reciprocal_verify,
)
from . import reciprocal_footprint as body


def interior_light(image, masks):
    """Include holes inside each footprint while avoiding its uncertain rim."""
    values = []
    for side, mask in zip((image, image[:, ::-1]), masks, strict=True):
        if not mask.any():
            return 0
        hull = cv.convexHull(cv.findNonZero(mask.astype("uint8")))
        filled = cv.fillConvexPoly(np.zeros_like(mask, "uint8"), hull, 1)
        interior = cv.erode(filled, np.ones((3, 3), "uint8"))
        if not interior.any():
            return 0
        values.append(side[:, : mask.shape[1]].max(2)[interior > 0].min())
    return min(values)


def measurements(grid, light_cut, color_cut):
    masks = body.footprints(body.brightness(grid), light_cut)
    gap, color = body.between(grid, masks)
    coverage = body.coverage(gap, color, color_cut)
    light = [interior_light(im, m) for im, m in zip(grid, masks, strict=True)]
    stats = np.column_stack([gap[:, 0].sum(1), coverage, light])
    return masks, gap, stats, reciprocal_scale.appearance(grid, gap, color_cut)


def covers_body(alert, masks):
    """Require majority overlap in both directions on the same end."""
    half = alert.shape[1] // 2
    for side, mask in zip(
        (alert[:, :half], alert[:, ::-1][:, :half]), masks, strict=True
    ):
        region = (
            cv.resize(
                mask.astype("uint8"), side.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        if 2 * np.count_nonzero(region & side) > max(alert.sum(), region.sum()):
            return True
    return False


@dataclass
class PairReview:
    axis: int
    light_cut: float
    color_cut: float
    support_cut: float
    width: float
    minimum: float
    low: np.ndarray
    high: np.ndarray
    check: Callable[[np.ndarray, np.ndarray], dict[str, np.ndarray]]

    names = ("pair_review_linear", "pair_review_neural")

    @classmethod
    def learn(cls, train, val, seed):
        axis = reciprocal.discover_axis(train, seed)
        if axis is None or not len(val):
            return None
        grid = np.concatenate(
            [reciprocal.downsample(train), reciprocal.downsample(val)]
        )
        if axis:
            grid = grid.swapaxes(1, 2)
        n = len(train)
        light = body.brightness(grid[:n])
        threshold = body.otsu(light)
        gap, color = body.between(grid[:n], body.footprints(light, threshold))
        if not gap.any():
            return None
        cut = body.otsu(color[gap])
        masks, gap, stats, colors = measurements(grid, threshold, cut)
        minimum = masks.sum((2, 3)).min() / np.prod(grid.shape[1:3])
        if not minimum or not stats[:, 0].min() or not stats[:, -1].min():
            return None
        traces = [
            reciprocal_section.trace(im, gap[i], axis) for i, im in enumerate(train)
        ]
        widths = [t.features[:, 0] for t in traces if t is not None]
        if not widths:
            return None
        width = float(np.median(np.concatenate(widths)))
        if width <= 0:
            return None
        frames = reciprocal_tilt.observations(train, val, [], axis, colors, width)
        check = reciprocal_verify.fit(frames, colors, width, n, seed)
        if check is None:
            return None
        return cls(
            axis,
            threshold,
            cut,
            reciprocal_tilt.color_cut(train),
            width,
            minimum,
            stats.min(0),
            stats.max(0),
            check,
        )

    def assess(self, image):
        oriented = image.swapaxes(0, 1) if self.axis else image
        grid = reciprocal.downsample([image])
        if self.axis:
            grid = grid.swapaxes(1, 2)
        masks, _, stats, colors = measurements(grid, self.light_cut, self.color_cut)
        if not ((stats >= self.low) & (stats <= self.high)).all():
            return None
        pair = [
            reciprocal_tilt.measure(side, colors[0], self.support_cut, self.width)
            for side in (oriented, oriented[:, ::-1])
        ]
        if any(row is None for row in pair):
            return None
        accepted = self.check(np.asarray([pair]), colors)
        return masks[0], accepted

    def options(self, image, prior):
        keep = [prior] * len(self.names)
        if prior.mean() < self.minimum:
            return keep
        evidence = self.assess(image)
        if evidence is None:
            return keep
        masks, accepted = evidence
        if not covers_body(prior.T if self.axis else prior, masks):
            return keep
        return [
            np.zeros_like(prior) if accepted[name][0] else prior
            for name in ("linear", "neural")
        ]
