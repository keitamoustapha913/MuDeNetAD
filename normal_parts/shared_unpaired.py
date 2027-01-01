"""Complete an extra component after matching the most compatible pair."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_conduit as previous
from .shared_casing import Casing, cues
from .shared_casing import Inspector as CasingInspector
from .shared_pairspan import PairSpan


@dataclass
class Extent:
    point: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    size: np.ndarray
    extra: np.ndarray
    foreground: np.ndarray

    def project(self, margin, shape):
        vertices = (
            np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (self.size + margin) / 2
        )
        vertices[:, 0] += margin[0] / 2
        polygon = np.rint(vertices @ self.axes + self.origin).astype("i")
        return cv.fillConvexPoly(np.zeros(shape, "B"), polygon, 1) > 0


@torch.no_grad()
def extents(image, pair, casing, points):
    field = cues(image)
    scale = image.shape[1] / field.shape[1]
    mask = (casing.net(torch.tensor(field)).numpy()[:, :, 0] > 0).astype("B")
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), "B"))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    _, labels, _, centers = cv.connectedComponentsWithStats(mask)
    saturated = (np.ptp(image, axis=2) > pair.level).astype("B")
    opened = cv.morphologyEx(saturated, cv.MORPH_OPEN, np.ones((9, 9), "B"))
    _, regions, stats, locations = cv.connectedComponentsWithStats(opened)
    ids = np.flatnonzero(stats[1:, 4] > 0.7 * pair.minimum * scale**2) + 1
    if not len(ids):
        return
    for point in points:
        j = labels[tuple(np.rint(point[::-1]).astype(int))]
        if not j:
            continue
        distances = np.linalg.norm(locations[ids] - scale * point, axis=1)
        if distances.min() > 0.5 * casing.extent * scale:
            continue
        k = ids[distances.argmin()]
        rect = cv.minAreaRect(np.argwhere(regions == k)[:, ::-1].astype("f"))
        box = cv.boxPoints(rect)
        dirs = (np.roll(box, -1, axis=0) - box)[:2]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        axis = dirs[np.argmax(abs(dirs @ casing.axis))]
        offset = (centers[j] * scale + (scale - 1) / 2 - rect[0]) @ axis
        if not offset:
            continue
        axis *= np.sign(offset)
        axes = np.stack([axis, [-axis[1], axis[0]]])
        size = np.ptp(box @ axes.T, axis=0)
        foreground = labels == j
        xy = np.argwhere(foreground)[:, ::-1] * scale + (scale - 1) / 2
        extra = np.ptp((xy - rect[0]) @ axes.T, axis=0) - size
        yield Extent(point, np.asarray(rect[0]), axes, size, extra, foreground)


def unmatched(pair, points):
    if len(points) != 3:
        return None
    errors = [abs(pair.shortfall(np.delete(points, i, axis=0))) for i in range(3)]
    if min(errors) > pair.tolerance or errors.count(min(errors)) != 1:
        return None
    return points[np.argmin(errors)]


@dataclass
class Unpaired:
    pair: PairSpan
    casing: Casing
    margin: np.ndarray

    @classmethod
    def learn(cls, pair, casing, images):
        if pair is None or casing is None or not len(images):
            return None
        values = [
            e.extra for im in images for e in extents(im, pair, casing, pair.points(im))
        ]
        if len(values) < len(images):
            return None
        margin = np.median(values, axis=0)
        if min(margin) <= 0:
            return None
        return cls(pair, casing, margin)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "color", "foreground", "complete"), prior)
        points = self.pair.points(image)
        candidate = unmatched(self.pair, points)
        if candidate is None or prior.all():
            return result
        for e in extents(image, self.pair, self.casing, [candidate]):
            result["color"] = e.project(np.zeros(2), prior.shape)
            result["foreground"] = (
                cv.resize(
                    e.foreground.astype("B"),
                    prior.shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            result["complete"] = e.project(self.margin, prior.shape)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    unpaired: Unpaired | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        current = base
        while current is not None and not isinstance(current, CasingInspector):
            current = getattr(current, "base", None)
        if current is None or base.conduit is None:
            return cls(base, None)
        return cls(base, Unpaired.learn(base.conduit.pair, current.casing, images))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.unpaired is None
            else self.unpaired.options(image, prior)["complete"]
        )
