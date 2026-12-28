"""Reconcile simultaneous compact-part and shaft warnings with exposed background."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .extent_sets import modes, proposals
from .site_exterior import signal
from .site_recenter import disk


def split(prior, r, area):
    if not area < prior.sum() < 4 * area:
        return None
    d = cv.distanceTransform(prior.astype("B"), cv.DIST_L2, 5)
    peaks = (d >= r - 0.5) & (d == cv.dilate(d, np.ones((r, r), "B")))
    found = []
    for y, x in zip(*np.where(peaks), strict=True):
        m = disk(prior.shape, (x, y), r)
        if m.sum() != area or (m & ~prior).any():
            continue
        border = cv.dilate(m.astype("B"), np.ones((3, 3), "B")) > 0
        if (border & prior & ~m).sum() < 3 * r:
            found.append(m)
            if len(found) > 1:
                return None
    if not found:
        return None
    return found[0], prior & ~found[0]


def shafts(im, sizes, r):
    votes = np.zeros(im.shape[:2], "i")
    rows = proposals(im)
    close = np.min(abs(rows[:, :1] / np.asarray(sizes) - 1), axis=1) < 0.05
    for level in np.unique(rows[close, 5]):
        marked = np.zeros(im.shape[:2], "B")
        for length, width, x, y, theta, _ in rows[close & (rows[:, 5] == level)]:
            if not 0.8 * r < width < 2 * r:
                continue
            d = np.array([np.cos(theta), np.sin(theta)]) * length / 2
            a, b = np.rint([[x, y] - d, [x, y] + d]).astype(int)
            cv.line(marked, a, b, 1, 2 * r)
        votes += marked
    return votes >= 3


def exposure(score, depth):
    return depth / (1 + np.exp(-score.clip(-30, 30)))


def opening(score, depth, limit):
    field = exposure(score, depth)
    if field.max() <= limit:
        return None
    y, x = np.unravel_index(field.argmax(), field.shape)
    _, labels = cv.connectedComponents(np.uint8(score > 0))
    if labels[y, x] == 0:
        return None
    return labels == labels[y, x]


@dataclass
class Conflict:
    outside: object
    sizes: list
    radius: int
    area: int
    limit: float
    names = ("conflict_shaft", "conflict_open", "conflict_margin")

    @classmethod
    def learn(cls, outside, center, train, val):
        if outside is None or center is None or not len(train) or not len(val):
            return None
        sizes = modes([proposals(im) for im in train[::8]])
        if len(sizes) != 2:
            return None
        limit = 0
        for im in val:
            pair = signal(im, outside.model)
            if pair is None:
                return None
            limit = max(limit, exposure(*pair).max())
        return cls(outside, sizes, 2 * outside.radius, center.area, limit)

    def expand(self, core):
        # A tiny exposed patch can be only a small fraction of a folded opening.
        equivalent = np.sqrt(core.sum() / np.pi)
        margin = round(max(self.radius / 6, self.radius - 1.5 * equivalent))
        element = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
        return cv.dilate(core.astype("B"), element) > 0

    def options(self, im, prior):
        parts = split(prior, self.radius, self.area)
        if parts is None:
            out = [prior] * len(self.names)
            if self.area / 8 < prior.sum() < 4 * self.area:
                pair = signal(im, self.outside.model)
                core = opening(*pair, self.limit) if pair is not None else None
                if core is not None and np.array_equal(core, prior):
                    out[-1] = self.expand(core)
            return out
        support = shafts(im, self.sizes, self.radius)
        backed = [(part & support).sum() > 0.5 * part.sum() for part in parts]
        if sum(backed) != 1:
            return [prior] * len(self.names)
        rest = parts[1 if backed[0] else 0]
        pair = signal(im, self.outside.model)
        core = opening(*pair, self.limit) if pair is not None else None
        if core is None:
            return [rest] * len(self.names)
        return [rest, core, self.expand(core)]
