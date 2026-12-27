"""Count recurring appearances in a set of moving crops with a shared encoder."""

import cv2 as cv
import numpy as np
import torch

from .conserved import inputs


def align(im, search, peaks):
    # Estimate the observation scale from the energy of the learned filter.
    radius = round(search.outer * max(im.shape[:2]) / 192)
    width = 4 * radius + 1
    return [
        cv.getRectSubPix(im, (width, width), tuple(p[:2].astype("f"))) for p in peaks
    ]


@torch.no_grad()
def embed(crops, model):
    net, mu, sd = model
    x = torch.stack([inputs(c, 8) for c in crops])
    y = net((x - mu) / sd)
    # Pool without retaining frame coordinates or the order of the objects.
    return y.mean(1).numpy()


def axes(x):
    # The independent-part covariance is k times the marginal covariance.
    n, _, d = x.shape
    z = x.astype(float) - x.mean((0, 1))
    v = z.reshape(-1, d)
    eigen, basis = np.linalg.eigh(v.T @ v / n)
    keep = eigen > max(eigen[-1] * 0.001, 1e-10)
    if not keep.any():
        return np.empty((d, 0))
    whiten = basis[:, keep] / np.sqrt(eigen[keep])
    sums = z.sum(1) @ whiten
    return whiten @ np.linalg.eigh(sums.T @ sums / n)[1]


def best_split(x, held):
    candidates = []
    for axis in axes(x).T:
        values = x @ axis
        ordered = np.sort(values, 1)
        for i in range(1, x.shape[1]):
            a, b = (
                np.quantile(ordered[:, i - 1], 0.95),
                np.quantile(ordered[:, i], 0.05),
            )
            if a >= b:
                continue
            cut = (a + b) / 2
            agreement = (((held @ axis) < cut).sum(1) == i).mean()
            candidates.append((float(agreement), float(b - a), i, axis, cut))
    if not candidates:
        return None
    return max(candidates, key=lambda v: v[:2])


def footprint(points, shape, radius):
    area = np.zeros(shape, "uint8")
    hull = cv.convexHull(np.int32(points.reshape(-1, 2)))
    cv.fillConvexPoly(area, hull, 1)
    return (
        cv.dilate(
            area, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        )
        > 0
    )


class ObjectQuantity:
    def __init__(self, search, model, train, val):
        self.search = search
        self.model = model
        rows = np.stack([search.locate(im) for im in train])
        checks = np.stack([search.locate(im) for im in val])
        self.low = float(checks[:, -2, 2].min())
        self.high = float(checks[:, -1, 2].max())
        self.radius = round(search.outer * max(train[0].shape[:2]) / 192)
        self.area = footprint(rows[:, :-1, :2], train[0].shape[:2], self.radius)

        def collect(images, pts):
            return np.stack(
                [
                    embed(align(im, search, p[:-1]), model)
                    for im, p in zip(images, pts, strict=True)
                ]
            )

        x = collect(train, rows)
        held = collect(val, checks)
        self.split = best_split(x, held)
        self.report = {
            "count": search.count,
            "radius": self.radius,
            "low": self.low,
            "high": self.high,
            "area": int(self.area.sum()),
        }
        if self.split is not None:
            agreement, gap, i, axis, cut = self.split
            self.report.update(agreement=agreement, gap=gap, expected=i)
            self.report["held_counts"] = ((held @ axis < cut).sum(1)).tolist()

    def masks(self, im):
        peaks = self.search.locate(im)
        if peaks[-2, 2] < self.low:
            return {"short": self.area}
        if peaks[-1, 2] > self.high:
            return {"extra": self.area}
        if self.split is None:
            return {}
        agreement, _, i, axis, cut = self.split
        types = embed(align(im, self.search, peaks[:-1]), self.model) @ axis < cut
        if types.sum() == i:
            return {}
        changed = types if types.sum() > i else ~types
        small = np.zeros(self.area.shape, "uint8")
        for x, y, _ in peaks[:-1][changed]:
            cv.circle(small, (round(x), round(y)), self.radius, 1, -1)
        result = {"substitution": self.area, "visible": small > 0}
        if agreement >= 0.95:
            result["stable"] = self.area
        return result
