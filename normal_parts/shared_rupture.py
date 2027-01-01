"""Recover a fragmented partner from its learned casing and recurring color field."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_strands as previous
from .shared_latch import Latch, patches


def gap(patch, latch):
    """Longest interior interruption of the normally colored band."""
    pitch, edge = latch.pitch, latch.edge
    rows = (patch.field[:, edge - pitch : edge] > latch.pair.level).mean(1)
    inner = abs(np.arange(len(rows)) - 100) < patch.height / 2 - 0.7 * pitch
    blank = (rows < 0.1) & inner
    delta = np.diff(np.r_[False, blank, False].astype(int))
    return int((np.where(delta < 0)[0] - np.where(delta > 0)[0]).max(initial=0))


def project(patch, xy, shape):
    points = (xy - [60, 100]) @ patch.axes + patch.center
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(points).astype("i"), 1) > 0


@dataclass
class Rupture:
    latch: Latch
    bank: list
    limit: int

    @classmethod
    def learn(cls, latch, images, valid):
        if latch is None or latch.edge < latch.pitch or not len(valid):
            return None

        def views(data):
            return [p for im in data for p in list(patches(latch.casing, im))[:2]]

        bank = views(images)
        held = views(valid)
        if not bank or not held:
            return None
        return cls(latch, bank, max(gap(p, latch) for p in bank + held))

    def local(self, patch, shape):
        latch = self.latch
        ref = sorted(self.bank, key=lambda p: abs(p.height - patch.height))[:32]
        typical = (np.stack([p.field for p in ref]) > latch.pair.level).mean(0) > 0.5
        typical[:, : latch.edge - latch.pitch] = False
        missing = typical & (patch.field < latch.pair.level)
        raw = cv.morphologyEx(missing.astype("B"), cv.MORPH_CLOSE, np.ones((5, 5), "B"))
        n, labels, stats, _ = cv.connectedComponentsWithStats(raw)
        if n < 2:
            return np.zeros(shape, bool)
        y, x = np.where(labels == 1 + np.argmax(stats[1:, 4]))
        return project(
            patch, cv.convexHull(np.c_[x, y].astype("i")).reshape(-1, 2), shape
        )

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "local", "whole", "complete"), prior)
        if prior.any():
            return result
        pair = self.latch.pair
        points = pair.points(image)
        if len(points) != 1:
            return result
        scale = image.shape[1] / 160
        candidates = list(patches(self.latch.casing, image))[:2]
        if len(candidates) != 2:
            return result
        distances = [np.linalg.norm(p.center / scale - points[0]) for p in candidates]
        if not min(distances) < 0.5 * pair.scale < max(distances):
            return result
        patch = candidates[np.argmax(distances)]
        w = self.latch.casing.extent * scale
        h = patch.height
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [w / 2, h / 2] + [
            60,
            100,
        ]
        result["whole"] = project(patch, corners, prior.shape)
        result["local"] = self.local(patch, prior.shape)
        result["complete"] = result[
            "whole" if gap(patch, self.latch) > self.limit else "local"
        ]
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    rupture: Rupture | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Rupture.learn(base.base.base.latch, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.rupture is None
            else self.rupture.options(image, prior)["complete"]
        )
