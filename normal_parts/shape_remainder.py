"""Estimate missing material by aligning an intact template to a partial observation."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .landmark_support import field
from .tinted_shape import TintedShape


def bodies(image, table, level):
    _, labels, stats, centers = cv.connectedComponentsWithStats(
        np.uint8(field(table, image) > level)
    )
    return labels, stats[:, 4], centers


def complete(im, region, model):
    r = len(model.body) // 2
    y, x = np.where(region)
    center = (round(x.mean()), round(y.mean()))
    size = 2 * r + 1
    window = (4 * r + 1,) * 2
    seen = cv.getRectSubPix(region.astype("f"), window, center)
    light = cv.getRectSubPix(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f"), window, center
    )
    detail = np.maximum(0, light - cv.blur(light, (9, 9))).clip(0, 50) / 50
    detail[seen > 0] = 0
    ref = model.diff / model.limits["contrast"]
    tip = (ref > 0.1) & ~(
        cv.dilate(model.body.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
    )
    if not tip.any():
        return {}
    results = {}
    for angle in range(0, 360, 5):
        transform = cv.getRotationMatrix2D((r, r), angle, 1)
        body = cv.warpAffine(model.body.astype("f"), transform, (size, size))
        trace = cv.warpAffine(tip.astype("f"), transform, (size, size))
        coverage = cv.matchTemplate(seen, body, cv.TM_CCORR) / region.sum()
        evidence = cv.matchTemplate(detail, trace, cv.TM_CCORR) / trace.sum()
        for w in (0.0, 0.25, 0.5, 1.0):
            _, peak, _, pt = cv.minMaxLoc(coverage + w * evidence)
            if w not in results or peak > results[w][0]:
                mat = transform.copy()
                mat[:, 2] += np.array(center) - 2 * r + pt
                results[w] = (peak, mat)
    out = {}
    for w, (_, mat) in results.items():
        missing = (
            cv.warpAffine(model.body.astype("f"), mat, region.shape[::-1]) > 0.5
        ) & ~region
        distance = cv.distanceTransform(np.uint8(missing), cv.DIST_L2, 5)
        _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(missing))
        if len(stats) > 1:
            j = 1 + int(stats[1:, 4].argmax())
            core = labels == j
            if stats[j, 4] > 0.1 * model.limits["area"]:
                out[f"{w}_core"] = core
                out[f"{w}_near"] = missing & (
                    cv.dilate(np.uint8(core), np.ones((9, 9), np.uint8)) > 0
                )
            if distance.max() > 0.15 * np.sqrt(model.limits["area"]):
                out[f"{w}_deep"] = missing
        for width in (1, 3, 5):
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
            out[f"{w}_{width}"] = cv.dilate(missing.astype("uint8"), kernel) > 0
    return out


@dataclass
class Remainder:
    model: TintedShape
    limits: dict

    @classmethod
    def learn(cls, train, val, table, model=None):
        model = model or TintedShape.learn(train, val, table)
        if model is None:
            return None
        area = model.limits["area"]

        def amounts(im):
            sizes = bodies(im, table, model.limits["level"])[1][1:]
            return sizes[sizes > 0.15 * area]

        sizes = [amounts(im) for im in train]
        count = int(np.median(list(map(len, sizes))))
        valid = [x for x in sizes if len(x) == count]
        if count < 2 or len(valid) < 0.8 * len(train):
            return None
        return cls(
            model,
            {
                "count": count,
                "low": float(np.quantile(np.concatenate(valid), 0.001)),
                **model.limits,
            },
        )

    def masks(self, image):
        labels, sizes, _ = bodies(image, self.model.table, self.limits["level"])
        ids = np.flatnonzero(sizes[1:] > 0.15 * self.limits["area"]) + 1
        if len(ids) != self.limits["count"]:
            return {}
        small = ids[sizes[ids] < self.limits["low"]]
        if len(small) != 1:
            return {}
        return self.propose(image, labels == small[0])

    def propose(self, image, region):
        return complete(image, region, self.model)
