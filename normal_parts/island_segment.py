"""Distill automatically discovered foreground supports into a local segmenter."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .island_surplus import IslandSurplus, extra, refine
from .linked import supports
from .mobile_texture import features, train_texture


def example(image, layout):
    level, radius, count = layout
    boxes = supports(image, level, radius)
    if len(boxes) != count:
        return None
    target = np.logical_or.reduce([refine(image, box, level, radius) for box in boxes])
    return np.dstack((features(image)[0], target))


def unmatched(mask, centers, spread):
    n, labels, stats, points = cv.connectedComponentsWithStats(np.uint8(mask))
    if n - 1 <= len(centers):
        return labels, []
    rows = np.column_stack((points[1:], stats[1:, cv.CC_STAT_AREA], np.arange(1, n)))
    # Pick the largest expected components first so noise cannot claim an anchor.
    order = np.argsort(-rows[:, 2])
    major = rows[order[: len(centers) + 1]]
    remaining = extra(major, centers, spread)
    return labels, remaining


@dataclass
class IslandSegment:
    layout_model: IslandSurplus
    net: torch.nn.Module
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        layout = IslandSurplus.learn(train, val)
        if layout is None:
            return None
        data = np.stack(
            [x for im in train if (x := example(im, layout.layout)) is not None]
        )
        with torch.random.fork_rng(devices=[]):
            net = train_texture(data, seed, steps=500)
        model = cls(layout, net, {})
        for im in val:
            for name, (area, mask) in model.responses(im):
                model.limits[name] = max(model.limits.get(name, 0), area)
        return model

    def responses(self, image):
        score = cv.resize(self.net.raw(features(image)[0]), image.shape[1::-1])
        for name, value in (("soft", -2), ("middle", 0), ("strong", 2)):
            labels, other = unmatched(
                score > value, self.layout_model.centers, self.layout_model.spread
            )
            if len(other):
                _, _, area, index = other[0]
                yield name, (int(area), labels == index)
            else:
                yield name, (0, None)

    def masks(self, image):
        masks = {
            key: mask
            for key, (area, mask) in self.responses(image)
            if area > self.limits[key]
        }
        if "strong" in masks and "soft" in masks:
            core = masks["strong"] & masks["soft"]
            if core.any():
                masks["core"] = core
        return masks


def prefer_segment(previous, area, core, limit):
    return (
        10 * core >= area
        and area > 2 * limit
        and (previous == 0 or previous > 4 * area)
    )


@dataclass
class SegmentInspector:
    prior: object
    segment: IslandSegment | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .component_inspector import ComponentInspector

        return cls(
            ComponentInspector.learn(train, val, seed),
            IslandSegment.learn(train, val, seed),
        )

    def predict(self, image):
        if self.segment is None:
            return self.prior.predict(image)
        shape = self.segment.layout_model.masks(image).get("cascade_shape")
        if shape is not None and shape.any():
            return shape
        previous = self.prior.predict(image)
        candidates = self.segment.masks(image)
        soft = candidates.get("soft")
        if soft is not None and prefer_segment(
            previous.sum(),
            soft.sum(),
            int(np.count_nonzero(candidates.get("core", False))),
            max(self.segment.limits.values()),
        ):
            return soft
        return previous
