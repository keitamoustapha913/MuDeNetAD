"""Extend a detected corner loss to the nearby intact edges."""

from dataclasses import dataclass

import numpy as np

from . import shared_unusual as previous
from .shared_border import Inspector as BorderInspector
from .shared_rimloss import Footprint, background


def first_edge(lines):
    valid = lines[lines.any(axis=1)]
    if len(valid) < 25:
        return None
    return round(np.median(valid.argmax(axis=1)))


def extrapolate(image, mask, fp, fractions=(0.25, 0.5, 0.75)):
    """Rotate a single exposed corner to the top left and fit its diagonal."""
    if not mask.any() or min(mask.shape) < 100 or not (fp.depth > 0).any():
        return mask
    exposed = background(image, fp.center, fp.radius)
    for k in range(4):
        m = np.rot90(mask, k)
        bg = np.rot90(exposed, k)
        h, w = m.shape
        ys, xs = np.where(np.rot90(fp.depth, k) > 0)
        y, x = np.where(m)
        if (
            x.min() > xs.min() + 8
            or y.min() > ys.min() + 8
            or x.max() > w * 0.4
            or y.max() > h * 0.4
        ):
            continue
        top = first_edge(~bg[:, x.max() + 1 : x.max() + 51].T)
        left = first_edge(~bg[y.max() + 1 : y.max() + 51, :])
        if top is None or left is None:
            return mask
        yy, xx = np.ogrid[:h, :w]
        contour = m
        if y.max() - top <= x.max() - left:
            top, left = left, top
            yy, xx = xx, yy
            contour = m.T
        occupied = contour.any(axis=1)
        first, end = np.flatnonzero(occupied)[[0, -1]]
        if end - first < 10 or end <= top:
            return mask
        edge = np.where(occupied, contour.shape[1] - 1 - contour[:, ::-1].argmax(1), -1)
        slopes = []
        for fraction in fractions:
            mid = first + round((end - first) * fraction)
            if mid <= top + 2 or mid < 2 or mid + 2 >= len(edge):
                continue
            value = np.median(edge[mid - 2 : mid + 3])
            if value >= 0:
                slopes.append((value - edge.max()) / (mid - top))
        if not slopes or (slope := np.median(slopes)) >= 0:
            return mask
        extension = (
            (yy >= top)
            & (xx >= left)
            & (xx <= edge.max() + (yy - top) * slope)
            & (yy < end + (end - top) * 0.5)
        )
        return np.rot90(m | extension, -k)
    return mask


@dataclass
class Corner:
    fp: Footprint
    samples: int

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "early", "late", "complete"), prior)
        if prior.any():
            mask = self.fp.predict(image)
            if (mask & prior).any():
                for key, fractions in (
                    ("early", (0.25,)),
                    ("late", (0.75,)),
                    ("complete", (0.25, 0.5, 0.75)),
                ):
                    result[key] = prior | extrapolate(image, mask, self.fp, fractions)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    corner: Corner | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, BorderInspector):
            layer = getattr(layer, "base", None)
        border = layer.border if layer else None
        return cls(base, Corner(border.fp, border.samples) if border else None)

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.corner is None
            else self.corner.options(image, prior)["complete"]
        )
