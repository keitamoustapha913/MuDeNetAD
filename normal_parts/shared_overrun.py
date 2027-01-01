"""Estimate the missing attachment from the opposite end of a displaced link."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_rupture as previous
from .shared_conduit import Conduit, observe


@dataclass
class Tip:
    start: int
    offset: int
    x: np.ndarray
    y: np.ndarray
    origin: np.ndarray
    axes: np.ndarray


def tips(image, conduit, adjust=True):
    obs = observe(image, conduit.pair)
    if obs is None:
        return None
    color, _, p = obs
    if (
        color.max() <= 0
        or np.linalg.norm(conduit.colors - color, axis=1).min() > conduit.limit
    ):
        return None
    direction = p[1] - p[0]
    distance = np.linalg.norm(direction)
    u = direction / distance
    if adjust:
        # Keep the link's channel ratios even when a housing casts a shadow.
        bright = image.max(2).astype("f") / color.max()
        near = (np.linalg.norm(image - color * bright[:, :, None], axis=2) < 35).astype(
            "B"
        )
    else:
        near = cv.inRange(image, color - 75, color + 75)
    near[np.ptp(image, axis=2) < 60] = 0
    near = cv.morphologyEx(near, cv.MORPH_OPEN, np.ones((4, 4), "B"))
    span = round(distance * 0.30)
    steps = np.arange(-span, span + 1)
    results = []
    for origin, sign in zip(p, (1, -1), strict=True):
        axis = u * sign
        axes = np.array([axis, [-axis[1], axis[0]]])
        coords = origin + steps[:, None, None] * axes[1] + steps[:, None] * axis
        patch = cv.remap(near, coords.astype("f"), None, cv.INTER_NEAREST)
        n, labels, stats, _ = cv.connectedComponentsWithStats(patch)
        candidates = []
        for j in range(1, n):
            left, _, width, _, area = stats[j]
            if (
                left + width - 1 < span * 1.5
                or area < 100
                or area > 2.5 * conduit.radius * (width - 1)
            ):
                continue
            y, x = np.where(labels == j)
            offset = int(np.median(y[x < left + 10])) - span
            candidates.append(
                Tip(int(left) - span, offset, x - span, y - span, origin, axes)
            )
        if not candidates:
            return None
        results.append(min(candidates, key=lambda t: t.start))
    return sorted(results, key=lambda t: t.start)


@dataclass
class Overrun:
    conduit: Conduit
    limit: float
    typical: float
    slope: float

    @classmethod
    def learn(cls, conduit, images, valid):
        if conduit is None:
            return None
        train = [t for im in images if (t := tips(im, conduit))]
        held = [t for im in valid if (t := tips(im, conduit))]
        if not train or not held:
            return None
        offsets = np.array([[a.offset, b.offset] for a, b in train], float)
        x = offsets.ravel()
        y = offsets[:, ::-1].ravel()
        if x @ x == 0:
            return None
        slope = float(x @ y / (x @ x))
        starts = [t.start for pair in train for t in pair]
        limit = min(pair[0].start for pair in train + held) - conduit.radius
        return cls(conduit, limit, float(np.median(starts)), slope)

    def outlines(self, tip, other, shape):
        mask = np.zeros(shape, "B")
        radius = self.conduit.radius

        def paint(x, y):
            points = np.rint(np.c_[x, y] @ tip.axes + tip.origin).astype("i")
            cv.polylines(mask, [points], False, 1, 2 * (radius - 1))

        xs = np.unique(tip.x)
        ys = np.array([np.median(tip.y[tip.x == i]) for i in xs])
        paint(xs, ys)
        raw = mask > 0
        pos = other.offset * self.slope
        paint([self.typical - 2 * radius, xs[-1]], [pos, ys[-1]])
        box = self.conduit.terminal * [-1, 1] + [0, pos]
        cv.fillConvexPoly(mask, np.rint(box @ tip.axes + tip.origin).astype("i"), 1)
        return raw, mask > 0

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "direct", "visible", "complete"), prior)
        if prior.all():
            return result
        for adjust in (False, True):
            pair = tips(image, self.conduit, adjust)
            if pair is None or not pair[0].start < self.limit <= pair[1].start:
                continue
            raw, full = self.outlines(*pair, prior.shape)
            if adjust:
                result["visible"], result["complete"] = raw, full
            else:
                result["direct"] = full
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    overrun: Overrun | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        strands = base.base.strands
        return cls(
            base, Overrun.learn(strands.conduit if strands else None, images, valid)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.overrun is None
            else self.overrun.options(image, prior)["complete"]
        )
