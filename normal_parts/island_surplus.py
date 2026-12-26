"""Find surplus foreground objects after assigning normal spatial roles."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from .island_appearance import discover
from .linked import rectangle, supports


def extra(boxes, centers, spread):
    if len(boxes) <= len(centers):
        return []
    distances = np.linalg.norm(
        (boxes[None, :, :2] - centers[:, None]) / spread[:, None], axis=-1
    )
    _, assigned = linear_sum_assignment(distances)
    keep = np.ones(len(boxes), bool)
    keep[assigned] = False
    return boxes[keep]


def aspect(box):
    return min(box[2:4]) / max(box[2:4])


def refine(image, box, level, radius):
    roi = np.zeros(image.shape[:2], np.uint8)
    rectangle(roi, box, 1)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    dist = cv.distanceTransform(np.uint8(gray > level), cv.DIST_L2, 5)
    core = np.uint8((dist > radius) & (roi > 0))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return (cv.dilate(core, kernel) > 0) & (roi > 0)


@dataclass
class IslandSurplus:
    layout: tuple
    centers: np.ndarray
    spread: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val):
        layout = discover(train)
        if layout is None:
            return None
        level, radius, count = layout
        normal = [supports(im, level, radius) for im in train]
        centers = np.array([v[:, :2] for v in normal if len(v) == count])
        if len(centers) < 0.98 * len(train):
            return None
        ratio = min(aspect(b) for v in normal if len(v) == count for b in v)
        model = cls(
            layout,
            centers.mean(0),
            centers.std(0).clip(radius),
            {"aspect": float(ratio)},
        )
        for split in (train, val):
            for image in split:
                for key, boxes in model.candidates(image):
                    area = max((float(w * h) for x, y, w, h, a in boxes), default=0.0)
                    model.limits[key] = max(area, model.limits.get(key, 0.0))
        return model

    def candidates(self, image):
        level, radius, _ = self.layout
        for name, scale in (("normal", 1.0), ("half", 0.5), ("third", 1 / 3)):
            boxes = supports(image, level, max(1, round(radius * scale)))
            yield name, extra(boxes, self.centers, self.spread)

    def masks(self, image):
        masks = {}
        candidates = list(self.candidates(image))
        for key, boxes in candidates:
            mask = np.zeros(image.shape[:2], np.uint8)
            for box in boxes:
                if box[2] * box[3] > self.limits[key]:
                    rectangle(mask, box, 1)
            if mask.any():
                masks[key] = mask > 0
        level, radius, _ = self.layout
        for key, boxes in candidates:
            if key not in ("normal", "half") or key not in masks:
                continue
            r = radius if key == "normal" else max(1, round(radius / 2))
            for box in boxes:
                if (
                    box[2] * box[3] <= self.limits[key]
                    or aspect(box) < self.limits["aspect"]
                ):
                    continue
                region = np.zeros(image.shape[:2], np.uint8)
                rectangle(region, box, 1)
                for suffix, proposal in (
                    ("box", region > 0),
                    ("shape", refine(image, box, level, r)),
                ):
                    name = key + "_" + suffix
                    masks[name] = masks.get(name, False) | proposal
        for suffix in ("box", "shape"):
            for name in ("normal", "half"):
                if name + "_" + suffix in masks:
                    masks["cascade_" + suffix] = masks[name + "_" + suffix]
                    break
        return masks


@dataclass
class SurplusInspector:
    prior: object
    surplus: IslandSurplus | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .component_inspector import ComponentInspector

        return cls(
            ComponentInspector.learn(train, val, seed), IslandSurplus.learn(train, val)
        )

    def predict(self, image):
        if self.surplus is not None:
            mask = self.surplus.masks(image).get("cascade_shape")
            if mask is not None and mask.any():
                return mask
        return self.prior.predict(image)
