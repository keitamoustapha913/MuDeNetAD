"""Learn persistent separators after registering the stationary scene."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .constellation import chroma
from .constellation import discover as slots
from .neighbor_strip import (
    calibrate,
    discover,
    fit,
    gray,
    grid,
    offset,
    project,
    sample,
    scores,
    support,
)


def stationary(image, cut):
    g = gray(image)
    g[chroma(image) > cut] = np.median(g)
    return g


def register(template, im, points):
    shift = offset(im, template)
    initial = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    if points is None or len(points) < 4:
        return initial
    dst, valid, _ = cv.calcOpticalFlowPyrLK(
        template,
        im,
        points,
        np.float32(points + shift),
        flags=cv.OPTFLOW_USE_INITIAL_FLOW,
    )
    good = valid.ravel() > 0
    if good.sum() < 4:
        return initial
    mat, mask = cv.estimateAffinePartial2D(points[good], dst[good])
    if mat is None or mask.sum() < good.sum() / 2:
        return initial
    return np.float32(mat)


def corners(template):
    return cv.goodFeaturesToTrack(template, 150, 0.02, min(template.shape) // 24)


def warp(im, mat):
    return cv.warpAffine(
        im, mat, im.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )


def observe(im, mat, strips):
    return np.stack(
        [sample(im, cv.transform(grid(mid, axis), mat)) for mid, axis in strips]
    )


def fit_geometry(train, centers, cut, mode="full"):
    images = [stationary(im, cut) for im in train[::4]]
    template = np.uint8(np.median(images, axis=0))
    if mode != "fixed":
        for _ in range(2):
            pts = corners(template) if mode == "full" else None
            aligned = [warp(g, register(template, g, pts)) for g in images]
            template = np.uint8(np.median(aligned, axis=0))
    return Geometry(template, cut, discover(template, centers), mode)


@dataclass
class Geometry:
    template: np.ndarray
    cut: float
    strips: list
    mode: str

    def scan(self, image):
        g = stationary(image, self.cut)
        mat = np.eye(2, 3, dtype="f")
        if self.mode != "fixed":
            pts = corners(self.template) if self.mode == "full" else None
            mat = register(self.template, g, pts)
        return observe(g, mat, self.strips), mat

    def outline(self, mat, widths, flags):
        transform = [
            (mat[:, :2] @ m + mat[:, 2], mat[:, :2] @ a) for m, a in self.strips
        ]
        return project(self.template.shape, transform, widths, 0, flags)


@dataclass
class Trellis:
    geometry: Geometry
    widths: list
    net: object
    limits: np.ndarray

    @classmethod
    def learn(cls, train, val, seed):
        found = slots(train)
        if found is None:
            return None
        geom = fit_geometry(train, *found)
        x = np.stack([geom.scan(im)[0] for im in train])
        v = np.stack([geom.scan(im)[0] for im in val])
        return cls.from_profiles(geom, x, v, seed)

    @classmethod
    def from_profiles(cls, geom, x, v, seed, contrast=False):
        net = None if contrast else fit(x, seed)
        return cls(geom, support(x), net, calibrate(scores(v, net)))

    def flags(self, x):
        return scores(x, self.net)[:, :, 0] < self.limits

    def predict(self, image, prior):
        profile, mat = self.geometry.scan(image)
        flags = self.flags(profile[None])[0]
        if not flags.any():
            return prior
        return self.geometry.outline(mat, self.widths, flags)
