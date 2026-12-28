"""Cross-check recurring support geometry with a learned texture segmentation."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import bridge_surface as surface
from .bridge import ends


def observe(im, b, model):
    score = surface.surface_scores(im, b, model)
    rects = sorted(surface.solids(score, b))
    return rects, surface.loose(score, rects, b)


def dimensions(rect):
    center, (w, h), angle = rect
    if abs(angle) > 45:
        angle -= np.sign(angle) * 90
        w, h = h, w
    return np.array(center) - 1, w, h, angle


def measure(im, b, rects):
    boxes = ends(im, b.cut)
    if len(rects) != 2 or len(boxes) != 2:
        return []
    width = max(1, round(b.width))
    neutral = cv.blur(im.min(2).astype("f"), (width, width))
    rows = []
    for rect, (_, _, _, height) in zip(rects, boxes, strict=True):
        center, w, h, angle = dimensions(rect)
        expected = b.heights[np.argmin(abs(b.heights - height))]
        if abs(w - b.depth) > b.pitch or abs(h - expected) > b.pitch:
            return []
        mask = surface.box(im.shape[:2], center, w, h, angle)
        _, peak, _, point = cv.minMaxLoc(neutral, mask=mask.astype("B"))
        rows.append((np.array([height - expected, h - expected, peak]), point))
    return rows


@dataclass
class Housing:
    bridge: object
    model: tuple
    direction: np.ndarray
    limits: np.ndarray
    names = ("housing_texture", "housing_size", "housing_light", "housing_boundary")

    @classmethod
    def learn(cls, visible, train, val, seed):
        if visible is None or not len(train) or not len(val):
            return None
        b = visible.bridge
        direction = surface.support_color(b, train)
        if direction is None:
            return None
        model = surface.train_texture(b, train, seed)
        if model is None:
            return None
        return cls.calibrate(
            b,
            model,
            direction,
            [(b.orient(image), observe(b.orient(image), b, model)) for image in val],
        )

    @classmethod
    def calibrate(cls, b, model, direction, samples):
        values = []
        for im, (rects, loose) in samples:
            if (
                loose is not None
                or len(rects) != 2
                or surface.terminal(im, b, rects, direction)
            ):
                return None
            values.extend(v for v, _ in measure(im, b, rects))
        if not values or len(values) < 1.6 * len(samples):
            return None
        limits = np.max(values, 0)
        limits[2] += np.std(np.asarray(values)[:, 2])
        return cls(b, model, direction, limits)

    def review(self, im, prior, rects, loose):
        b = self.bridge
        options = surface.terminal(im, b, rects, self.direction)
        candidate = next(iter(options.values()), loose)
        if candidate is not None:
            outline = b.orient(candidate)
            return [outline] * 3 + [self.boundary(prior, outline)]
        rows = measure(im, b, rects)
        for rect, (values, _) in zip(rects, rows):
            if (values[:2] > self.limits[:2]).all():
                center, _, h, a = dimensions(rect)
                mask = b.orient(surface.box(im.shape[:2], center, b.depth, h, a))
                return [prior, mask, mask, self.boundary(prior, mask)]
        if rows and not prior.any():
            values, point = max(rows, key=lambda row: row[0][2])
            if values[2] > self.limits[2]:
                mask = np.zeros(im.shape[:2], "B")
                cv.circle(mask, point, round(b.pitch * 0.75), 1, -1)
                return [prior, prior] + [b.orient(mask > 0)] * 2
        return [prior] * len(self.names)

    def boundary(self, prior, outline):
        # Allow one pixel of rounding uncertainty where two predictions agree.
        if outline.sum() <= self.bridge.pitch * self.bridge.depth or not prior.any():
            return outline
        band = cv.dilate(outline.astype("B"), np.ones((3, 3), "B")) > 0
        return outline | (prior & band)

    def options(self, image, prior):
        if prior.mean() > 0.25:
            return [prior] * len(self.names)
        im = self.bridge.orient(image)
        return self.review(im, prior, *observe(im, self.bridge, self.model))
