"""Narrow full-region warnings using material contrast and occupied background."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .repeatable import interior
from .site_region_transfer import full, probabilities
from .site_tile_texture import component


def simplefield(im):
    s = cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 1].astype("f")
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    f = cv.resize(
        np.dstack((s, g, g * g)), None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA
    )
    a = cv.blur(f, (17, 17))
    return np.dstack(
        (cv.blur(f[:, :, 0], (3, 3)), np.sqrt((a[:, :, 2] - a[:, :, 1] ** 2).clip(0)))
    )


def relative(values):
    return values.min(axis=-2) / values.mean(axis=-2).clip(1e-6)


def saturation(im):
    return cv.cvtColor(im, cv.COLOR_BGR2HSV)[::4, ::4, 1]


def intrusion(im, points, stable, cut, radius):
    coords = np.argwhere(stable & (saturation(im) > cut))[:, ::-1] * 4
    distances = np.linalg.norm(coords[:, None] - points[None, :-1, :2], axis=2)
    nearby = distances < 1.5 * radius
    index = nearby.sum(0).argmax()
    return index, distances[nearby[:, index], index]


@dataclass
class Extension:
    model: object
    stable: np.ndarray
    cut: float
    limit: int

    @classmethod
    def learn(cls, model, train, val):
        if model is None:
            return None
        c = model.crowd
        q = np.uint8(
            np.percentile(np.stack([saturation(im) for im in train]), 99, axis=0)
        )
        cut = cv.threshold(q, 0, 1, cv.THRESH_OTSU)[0]
        distance = cv.distanceTransform(np.uint8(~c.part), cv.DIST_L2, 5)[::4, ::4]
        stable = (q < cut) & (distance < c.radius)

        def amount(im):
            pts = np.column_stack(c.detector.locate(im))
            return len(intrusion(im, pts, stable, cut, c.radius)[1])

        return cls(model, stable, cut, max(map(amount, val)))

    def proposal(self, im, m):
        c = self.model.crowd
        if (m & c.part).sum() <= 0.5 * (m | c.part).sum():
            return None
        points = np.column_stack(c.detector.locate(im))
        if not points[-2, 2] > c.limit >= points[-1, 2]:
            return None
        i, d = intrusion(im, points, self.stable, self.cut, c.radius)
        if len(d) <= self.limit:
            return None
        center = tuple(np.rint(points[i, :2]).astype(int))
        radius = round(np.percentile(d, 95))
        if radius <= c.radius:
            return None
        return cv.circle(np.zeros(m.shape, "uint8"), center, radius, 1, -1) > 0


@dataclass
class MaterialRange:
    names = ("relative_min", "compact_min", "spread_min", "extension")
    ref: object
    limits: list
    extension: object

    @classmethod
    def learn(cls, ref, model, train, val):
        if ref is None:
            return None
        bank = np.stack([simplefield(im) for ims in (train, val) for im in ims])
        limits = []
        for mask in ref.masks:
            x = bank[:, interior(mask)]
            limits.append((relative(x).min(0), np.percentile(x, 0.1, axis=(0, 1))))
        return cls(ref, limits, Extension.learn(model, train, val))

    def options(self, im, prior):
        result = [prior] * len(self.names)
        if not prior.any():
            return result
        for i, m in enumerate(self.ref.masks):
            if not np.array_equal(prior, full(m, prior.shape)):
                continue
            core = interior(m)
            if probabilities(self.ref.model, im)[core, i].mean() < 0.5:
                return result
            f = simplefield(im)
            limit, cut = self.limits[i]
            ratio = relative(f[core]) / limit.clip(1e-6)
            j = ratio.argmin()
            if ratio[j] < 1:
                patch = component(-f[:, :, j], m, -cut[j])
                if patch.any():
                    result[0] = full(patch, prior.shape)
                    if (patch & core).any() and patch.sum() < 0.5 * m.sum():
                        result[1] = result[0]
                        if j == 1:
                            patch = m & (
                                cv.dilate(
                                    np.uint8(patch),
                                    cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)),
                                )
                                > 0
                            )
                        result[2] = full(patch, prior.shape)
            result[3] = result[2]
            if self.extension is not None:
                candidate = self.extension.proposal(im, prior)
                if candidate is not None:
                    result[3] = candidate
            return result
        return result
