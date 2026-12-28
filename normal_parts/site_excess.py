"""Identify excess material beyond the normal reach of neural landmarks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .area_landmarks import learn_landmarks
from .materials import compartments
from .site_crowd import locate


def region(parts, idx, r):
    other = np.logical_or.reduce([m for j, m in enumerate(parts) if j != idx])
    d = cv.distanceTransform(np.uint8(~parts[idx]), cv.DIST_L2, 5)
    gap = cv.distanceTransform(np.uint8(~other), cv.DIST_L2, 5)
    return (d < r) & (gap > 3)


def distance(shape, pts):
    m = np.ones(shape, "B")
    for x, y, _ in pts[:-1]:
        m[min(round(y), shape[0] - 1), min(round(x), shape[1] - 1)] = 0
    return cv.distanceTransform(m, cv.DIST_L2, 5)


def material(im, p, mask, level, limit):
    x, y = p[:-1, :2].astype(int).T
    if p[-1, 2] > limit or p[-2, 2] <= limit or not mask[y, x].all():
        return None
    active = (cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 1] > level) & mask
    return active


def sample(im, p, mask, level, limit):
    active = material(im, p, mask, level, limit)
    if active is None:
        return None
    return active, distance(active.shape, p)


def candidate(row, cut):
    if row is None:
        return None
    a, d = row
    n, l, st, _ = cv.connectedComponentsWithStats(np.uint8(a & (d > cut)))
    if n > 1:
        return l == 1 + st[1:, 4].argmax()


def replace(old, new):
    return new > 2 * old


@dataclass
class Excess:
    detector: object
    mask: np.ndarray
    level: float
    limit: float
    cuts: dict
    maxima: dict

    @classmethod
    def learn(cls, train, val, seed):
        setup = landmarks(train, val, seed)
        if setup is None:
            return None
        detector, mask, level, limit, _, t, v = setup

        def rows(images, points):
            for im, p in zip(images, points, strict=True):
                row = sample(im, p, mask, level, limit)
                if row is not None and row[0].any():
                    yield row

        spans = [np.percentile(d[a], [95, 98, 99]) for a, d in rows(train, t)]
        if not spans:
            return None
        cuts = dict(
            zip(("near", "learned", "far"), np.median(spans, axis=0), strict=True)
        )
        maxima = dict.fromkeys(cuts, 0)
        for images, points in ((train, t), (val, v)):
            for row in rows(images, points):
                for tag, cut in cuts.items():
                    m = candidate(row, cut)
                    if m is not None:
                        maxima[tag] = max(maxima[tag], int(m.sum()))
        return cls(detector, mask, level, limit, cuts, maxima)

    def options(self, im):
        row = sample(
            im,
            np.column_stack(self.detector.locate(im)),
            self.mask,
            self.level,
            self.limit,
        )
        out = {}
        for tag, cut in self.cuts.items():
            m = candidate(row, cut)
            if m is not None and m.sum() > self.maxima[tag]:
                out[tag] = m
        return out

    def refine(self, im, previous):
        m = self.options(im).get("learned")
        return m if m is not None and replace(previous.sum(), m.sum()) else previous


def landmarks(train, val, seed):
    level, parts = compartments(train)
    if len(parts) < 2:
        return None
    detector = learn_landmarks(train, seed, refine=True)
    if not hasattr(detector, "radius"):
        return None
    t, v = locate(detector, train), locate(detector, val)
    limit = max(t[:, -1, 2].max(), v[:, -1, 2].max())
    r = round(detector.radius * max(train.shape[1:3]) / 96)
    if r < 2 or limit >= v[:, -2, 2].min():
        return None
    x, y = t[:, :-1, :2].astype(int).transpose(2, 0, 1)
    rates = [part[y, x].mean() for part in parts]
    if max(rates) <= 0.5:
        return None
    mask = region(parts, np.argmax(rates), r)
    return detector, mask, level, limit, r, t, v
