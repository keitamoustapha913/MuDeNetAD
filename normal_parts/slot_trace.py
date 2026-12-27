"""Follow a displaced extension without spreading into stationary edges."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .axis_completion import bins, features, grid, intensity
from .constellation import measurements
from .slot_insert import grow
from .slot_surface import SlotSurface


def propagate(parts, start, steps):
    front = start & parts
    for _ in range(steps):
        front = (cv.dilate(np.uint8(front), np.ones((3, 3), "B")) > 0) & parts
    return front


def trace(atlas, seen, offset, correct=True):
    r = atlas.r
    y, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
    slope = (x - atlas.start / 2) / (atlas.end - atlas.start / 2)
    dy = offset * slope
    strip = (x >= atlas.start) & (x <= atlas.end)
    parts = (
        cv.morphologyEx(np.uint8(seen & strip), cv.MORPH_CLOSE, np.ones((3, 3), "B"))
        > 0
    )
    start = (abs(y - dy) < 3) & (x < atlas.start + atlas.size[0])
    front = propagate(parts, start, atlas.end - atlas.start - round(atlas.size[0]))
    active = front & (abs(y - dy) > 2.5)
    if active.sum() <= atlas.size[0] * 2:
        return None
    begin = max(atlas.start, np.percentile(x[active], 5) - atlas.size[0])
    near = front & (x < atlas.start + atlas.size[0] * 2)
    shift = np.clip(np.median((y - dy)[near]), -2, 2) if correct else 0
    expected = strip & (abs(y - dy - shift * slope) <= 2.5)
    return (grow(front) | expected) & (x >= begin)


def project(mask, p, r, shape):
    y, x = np.indices(shape)
    target = grid([2 * r, r], p.axis * [1, -1], x - p.center[0], y - p.center[1])
    return cv.remap(np.uint8(mask), target, None, cv.INTER_NEAREST) > 0


@dataclass
class Trace:
    surface: SlotSurface
    background: np.ndarray
    cut: float

    @classmethod
    def learn(cls, train, val, seed):
        surface = SlotSurface.learn(train, val, seed)
        if surface is None:
            return None
        return cls.from_surface(surface, train)

    @classmethod
    def from_surface(cls, surface, train):
        bg = np.median(train[::5], axis=0).astype("B")
        cut = cv.threshold(intensity(bg).astype("B"), 0, 1, cv.THRESH_OTSU)[0]
        return cls(surface, bg, cut)

    @torch.no_grad()
    def options(self, im):
        s = self.surface
        model = s.model
        atlas = model.atlas
        mass = measurements(im, s.cut, s.labels, atlas.count)[0][:, 0] / s.mass
        if mass.min() < 0.25 or mass.max() > 1.4:
            return {}
        rows = model.observe(im)
        if not rows or min(row[0] for row in rows) < model.short:
            return {}
        _, score, p, view = min(rows, key=lambda a: a[1])
        if score >= 0.75 * model.weak:
            return {}
        offset = model.net(torch.from_numpy(features(atlas, view, p, im.shape))).item()
        seen = model.colors[bins(view)]
        interior = intensity(p.crop(self.background, atlas.r)) < self.cut
        opts = {}
        for key in ("unfiltered", "direction", "full"):
            local = trace(
                atlas,
                seen if key == "unfiltered" else seen & interior,
                offset,
                key != "direction",
            )
            if local is not None:
                opts[key] = project(local, p, atlas.r, im.shape[:2])
        if opts:
            opts["before"] = model.extension(im, p, view, True)
        return opts

    def predict(self, im, prior):
        opts = self.options(im)
        if "full" in opts and np.array_equal(opts["before"], prior):
            return opts["full"]
        return prior
