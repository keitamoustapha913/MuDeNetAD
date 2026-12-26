"""Align unusual components by combining shape overlap and directional contrast."""

import cv2 as cv
import numpy as np

from .color_distance import indices
from .landmark_support import field
from .tinted_shape import TintedShape


def align(mask, image, model):
    n = len(model.body)
    r = n // 2
    y, x = np.where(mask)
    center = (round(x.mean()), round(y.mean()))
    window = (n + 2 * r,) * 2
    seen = cv.getRectSubPix(mask.astype("f"), window, center)
    light = cv.getRectSubPix(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f"), window, center
    )
    detail = np.clip(light - cv.blur(light, (9, 9)), 0, 50) / 50
    detail[seen > 0] = 0
    trace = (model.diff > model.limits["contrast"] * 0.1) & (
        cv.dilate(model.body.astype("uint8"), np.ones((7, 7), np.uint8)) == 0
    )
    if not trace.any():
        return {}
    best = {}
    for angle in range(0, 360, 3):
        mat = cv.getRotationMatrix2D((r, r), angle, 1)
        shape = cv.warpAffine(model.body.astype("f"), mat, (n, n))
        tip = cv.warpAffine(trace.astype("f"), mat, (n, n))
        overlap = (
            2 * cv.matchTemplate(seen, shape, cv.TM_CCORR) / (shape.sum() + len(x))
        )
        support = cv.matchTemplate(detail, tip, cv.TM_CCORR) / max(1, tip.sum())
        for weight in (0.0, 0.15, 0.3):
            _, peak, _, pt = cv.minMaxLoc(overlap + weight * support)
            if weight not in best or peak > best[weight][0]:
                move = mat.copy()
                move[:, 2] += np.array(center) - 2 * r + pt
                best[weight] = (peak, move, overlap[pt[1], pt[0]])
    return best


class ExtensionFit(TintedShape):
    def masks(self, image):
        d = self.colors.table[indices(image)]
        threshold = self.colors.limits["1.0"][0]
        if d.max() < threshold:
            return {}
        area = self.limits["area"]
        known = field(self.table, image) > self.limits["level"]
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            np.uint8(d > 0.25 * threshold)
        )
        out = {}
        for j in np.flatnonzero(
            (stats[:, 4] > 0.35 * area) & (stats[:, 4] < 1.5 * area)
        ):
            if not j:
                continue
            mask = labels == j
            for weight, (_, mat, score) in align(mask, image, self).items():
                projection = cv.warpAffine(self.diff, mat, mask.shape[::-1])
                for minimum in (0.45, 0.6):
                    if score < minimum:
                        continue
                    for factor in (0.05, 0.1, 0.2):
                        proposal = mask | (
                            projection > self.limits["contrast"] * factor
                        )
                        if (proposal & known).sum() < 0.1 * area:
                            key = f"{weight}_{minimum}_{factor}"
                            out[key] = out.get(key, False) | proposal
        return out
