"""Recheck broad patch alarms against learned link continuity and color."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .bridge import ends, measure
from .color_abundance import RelativeAbundance


def deviations(image, bridge):
    im = bridge.orient(image)
    boxes = ends(im, bridge.cut)
    if len(boxes) != 2:
        return None
    left, right = boxes
    lo, hi = left[0] + left[2], right[0]
    width = max(1, round(bridge.width))
    if hi - lo < 10 * width:
        return None
    _, points, color = measure(im, boxes, bridge.cut)
    if points is None:
        return None
    size = max(1, round(width / 2))
    smooth = cv.blur(im[:, lo:hi].astype("f"), (size, size))
    # A bent link can change row from column to column.
    residual = np.linalg.norm(smooth - color, axis=2).min(0)[width:-width]
    return np.array([np.percentile(residual, 95), residual.max()])


@dataclass
class Continuity:
    bridge: object
    color: RelativeAbundance
    limits: np.ndarray
    names = ("continuity_only", "continuity_protected")

    @classmethod
    def learn(cls, visible, train, val):
        if visible is None or not len(train) or not len(val):
            return None
        b = visible.bridge
        values = [d for im in val if (d := deviations(im, b)) is not None]
        if len(values) < 0.8 * len(val):
            return None
        return cls(b, RelativeAbundance.learn(train, val), np.max(values, 0))

    def options(self, im, prior, upstream):
        keep = [prior, prior]
        area = prior.sum()
        if area < 10 * self.bridge.width**2 or area > prior.size / 2:
            return keep
        d = deviations(im, self.bridge)
        if d is None or (d > self.limits).any() or self.bridge.options(im):
            return keep
        if any(
            field.max() > limit
            for field, limit in zip(
                self.color.fields(im), self.color.limits["peaks"], strict=True
            )
        ):
            return keep
        clear = np.zeros_like(prior)
        # Preserve evidence added by the learned support detector or later checks.
        return [clear, clear if np.array_equal(prior, upstream) else prior]
