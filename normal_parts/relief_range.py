"""Separate field of view from the resolution of learned surface features."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .surface_relief import ReliefNet, dent, response


def views(image, points, radius):
    side = 4 * max(2, round(radius))
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(image, (side, side), tuple(np.float32(point[:2]))),
                (256, 256),
            )
            for point in points
        ]
    )


def regions():
    distance = np.hypot(*(np.indices((128, 128)) - 63.5))
    return distance < 27, (distance >= 27) & (distance < 54)


def backproject(mask, point, radius, shape):
    scale = max(2, round(radius)) / 32
    x, y = point[:2]
    transform = np.float32([[scale, 0, x - scale * 63.5], [0, scale, y - scale * 63.5]])
    return cv.warpAffine(np.float32(mask), transform, shape[::-1]) > 0.5


def segment(field, seeds, limit):
    if not seeds.any():
        return np.zeros_like(seeds)
    _, labels = cv.connectedComponents(np.uint8(field > min(limit, 0)))
    distance = cv.distanceTransform(np.uint8(~seeds), cv.DIST_L2, 5)
    return np.isin(labels, np.unique(labels[seeds])) & (distance <= 10)


@dataclass
class ReliefRange:
    net: ReliefNet
    radius: float
    limits: np.ndarray
    combined: np.ndarray

    @classmethod
    def learn(cls, train, val, rows, seed):
        radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
        data = np.concatenate(
            [
                views(im, row[:-1], radius)
                for im, row in zip(train, rows["train"], strict=True)
            ]
        )
        net = ReliefNet.learn(data, seed, steps=1100, damage=dent, clean_every=3)
        held = []
        bands = regions()
        for im, row in zip(val, rows["val"], strict=True):
            fields = response(net, views(im, row[:-1], radius))
            held.append([fields[:, band].max() for band in bands])
        limits = np.max(held, axis=0)
        combined = limits.copy()
        for start in range(0, len(data), len(rows["train"][0]) - 1):
            fields = response(net, data[start : start + len(rows["train"][0]) - 1])
            combined = np.maximum(combined, [fields[:, band].max() for band in bands])
        return cls(net, radius, limits, combined)

    def masks(self, image, row):
        points = row[:-1]
        fields = response(self.net, views(image, points, self.radius))
        inner, outer = regions()
        out = {
            name: np.zeros(image.shape[:2], bool)
            for name in ("inner", "outer", "global", "separate", "combined")
        }
        for field, point in zip(fields, points, strict=True):
            for name, band, limit in (
                ("inner", inner, self.limits[0]),
                ("outer", outer, self.limits[1]),
                ("global", inner | outer, self.limits.max()),
                ("combined", inner, self.combined[0]),
                ("combined", outer, self.combined[1]),
            ):
                seeds = (field > limit) & band
                if seeds.any():
                    out[name] |= backproject(
                        segment(field, seeds, limit),
                        point,
                        self.radius,
                        image.shape[:2],
                    )
        out["separate"] = out["inner"] | out["outer"]
        return out
