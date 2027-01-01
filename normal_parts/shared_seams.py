"""Learn which pairs of discovered regions normally have a visible separator."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .shared_territories import Inspector


def interfaces(layout, median):
    h, w = median.shape[:2]
    inside = cv.resize(layout.inside.astype("B"), (w, h)) > 0
    labels = cv.resize(
        layout.labels.astype("int32"), (w, h), interpolation=cv.INTER_NEAREST
    )
    if layout.count < 2 or not inside.any():
        return None
    bg = np.median(median[inside], 0)
    delta = np.abs(median - bg).mean(2)
    threshold = cv.threshold(delta.astype("B"), 0, 255, cv.THRESH_OTSU)[0]
    groups = [np.argwhere((labels == i) & inside) for i in range(layout.count)]
    if not all(map(len, groups)):
        return None
    centers = np.array([group.mean(0) for group in groups])
    points = np.argwhere(delta > threshold)
    dist = np.linalg.norm(points[:, None] - centers, axis=2)
    a, b = np.sort(dist.argsort()[:, :2], 1).T
    gap = np.linalg.norm(centers[a] - centers[b], axis=1)
    # Restrict support to the shared neighborhood of the two closest centers.
    rows = np.arange(len(points))
    ok = (np.abs(dist[rows, a] - dist[rows, b]) < 0.2 * gap) & (dist.min(1) < 0.7 * gap)
    pairs = []
    for i, j in np.unique(np.stack((a[ok], b[ok]), 1), axis=0):
        p = points[ok & (a == i) & (b == j)]
        axis = centers[i] - centers[j]
        scale = np.linalg.norm(axis)
        if scale == 0:
            continue
        # Trim junctions with other edges using the observed transverse spread.
        offset = p @ (axis / scale)
        radius = np.abs(offset - np.median(offset))
        p = p[radius <= max(1, 2.5 * np.median(radius))]
        if len(p) > 0.01 * scale**2:
            pairs.append(tuple(p.T))
    return (bg, threshold, pairs) if pairs else None


@dataclass
class Seams:
    reference: np.ndarray
    background: np.ndarray
    threshold: float
    pairs: list
    minimum: np.ndarray | None = None

    @classmethod
    def learn(cls, layout, train, valid):
        if layout is None or not len(train) or not len(valid):
            return None
        median = np.median(train, axis=0).astype("B")
        result = interfaces(layout, median)
        if result is None:
            return None
        model = cls(cv.cvtColor(median, cv.COLOR_BGR2GRAY), *result)
        model.minimum = np.minimum.reduce(
            [model.measure(im)[0] for bank in (train, valid) for im in bank]
        )
        return model

    def measure(self, image):
        h, w = self.reference.shape
        margin = max(1, min(h, w) // 30)
        crop = self.reference[margin:-margin, margin:-margin]
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        match = cv.matchTemplate(gray, crop, cv.TM_CCOEFF_NORMED)
        u, v = cv.minMaxLoc(match)[3]
        delta = cv.absdiff(image, tuple(self.background) + (0.0,)).mean(2)
        # Allow small local shifts after image-wide alignment.
        visible = cv.dilate((delta > self.threshold).astype("B"), np.ones((5, 5), "B"))
        aligned = []
        for y, x in self.pairs:
            yy, xx = y + v - margin, x + u - margin
            keep = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            aligned.append((yy[keep], xx[keep]))
        return np.array(
            [visible[y, x].mean() if len(y) else 1.0 for y, x in aligned]
        ), aligned

    def predict(self, image):
        coverage, aligned = self.measure(image)
        mask = np.zeros(self.reference.shape, bool)
        for i in np.flatnonzero(coverage < 0.75 * self.minimum):
            mask[aligned[i]] = True
        return mask


@dataclass
class RelationalInspector:
    base: Inspector
    seams: Seams | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = Inspector.learn(sources, images, valid, seed)
        return cls(base, Seams.learn(base.layout, images, valid))

    def predict(self, image):
        mask = self.base.predict(image)
        return mask if self.seams is None else mask | self.seams.predict(image)
