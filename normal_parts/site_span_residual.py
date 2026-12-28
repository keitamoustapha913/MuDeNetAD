"""Find detached material and unexpected texture between paired supports."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_span_texture import SpanTexture, interval


def detached(mask, width):
    """Keep colored components separated from both expected attachment sites."""
    _, ids, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = [
        i
        for i, (x, _, w, _, area) in enumerate(stats)
        if i and x > width and x + w < mask.shape[1] - width and area > width**2
    ]
    return np.isin(ids, keep)


def unexplained(field, visible, width):
    """Exclude even short visible fragments before grouping residual texture."""
    occupied = cv.dilate(visible, np.ones((7, 7), "B"))
    residual = (field > 0) & (occupied == 0)
    margin = max(1, round(width))
    residual[:, :margin] = False
    residual[:, -margin:] = False
    opened = cv.morphologyEx(residual.astype("B"), cv.MORPH_OPEN, np.ones((3, 3), "B"))
    smooth = cv.morphologyEx(opened, cv.MORPH_CLOSE, np.ones((9, 9), "B"))
    _, ids, stats, _ = cv.connectedComponentsWithStats(smooth)
    if len(stats) < 2:
        return np.zeros_like(residual)
    return ids == 1 + stats[1:, cv.CC_STAT_AREA].argmax()


def inspect(texture, bridge, image):
    im = bridge.orient(image)
    bounds = interval(bridge, im)
    if bounds is None:
        return None
    left, right = bounds
    region = im[:, left:right]
    visible = cv.morphologyEx(
        np.uint8(bridge.response(region) > bridge.cut / 2),
        cv.MORPH_OPEN,
        np.ones((3, 3), "B"),
    )
    field = cv.resize(texture.field(region, stride=2), (right - left, len(im)))
    return bounds, visible, unexplained(field, visible, bridge.width)


@dataclass
class SpanResidual:
    texture: SpanTexture
    limit: float

    @classmethod
    def learn(cls, texture, bridge, validation):
        areas = []
        for image in validation:
            result = inspect(texture, bridge, image)
            if result is not None:
                areas.append(int(result[2].sum()))
        return cls(texture, 1.5 * max(areas)) if areas else None

    def predict(self, bridge, image, prior):
        if prior.any():
            return prior
        result = inspect(self.texture, bridge, image)
        if result is None:
            return prior
        (left, right), visible, residual = result
        mask = detached(visible, bridge.width)
        if residual.sum() > self.limit:
            mask |= residual
        out = np.zeros_like(prior)
        oriented = out.T if bridge.axis else out
        oriented[:, left:right] = mask
        return out
