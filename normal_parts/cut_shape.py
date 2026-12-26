"""Fit surviving silhouettes from virtual cuts through a learned normal body."""

import cv2 as cv
import numpy as np

from .shape_remainder import Remainder


def parts(body, amount):
    # Cut across the long axis in both directions, preserving the observed area.
    columns = np.where(body)[1]
    for sign in (-1, 1):
        for fraction in (0.9, 1, 1.1):
            bound = np.quantile(
                sign * columns, min(1, fraction * amount / len(columns))
            )
            yield sign, body & (sign * np.arange(body.shape[1]) <= bound)


def fit(image, region, model):
    r = len(model.body) // 2
    y, x = np.where(region)
    center = (round(x.mean()), round(y.mean()))
    window = (4 * r + 1,) * 2
    seen = cv.getRectSubPix(region.astype("f"), window, center)
    light = cv.getRectSubPix(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f"), window, center
    )
    detail = (light - cv.blur(light, (9, 9))).clip(0, 50) / 50
    detail[seen > 0] = 0
    full = model.diff > 0.1 * model.limits["contrast"]
    tip = full & ~(cv.dilate(model.body.astype("uint8"), np.ones((7, 7), np.uint8)) > 0)
    if not tip.any():
        return {}
    results = {}
    plans = list(parts(model.body, len(x)))
    for angle in range(0, 360, 5):
        transform = cv.getRotationMatrix2D((r, r), angle, 1)
        trace = cv.warpAffine(tip.astype("f"), transform, model.body.shape)
        evidence = cv.matchTemplate(detail, trace, cv.TM_CCORR) / max(1, trace.sum())
        for sign, part in plans:
            rotated = cv.warpAffine(part.astype("f"), transform, model.body.shape)
            agreement = (
                2
                * cv.matchTemplate(seen, rotated, cv.TM_CCORR)
                / (len(x) + rotated.sum())
            )
            for weight in (0.0, 0.15, 0.3):
                _, peak, _, pt = cv.minMaxLoc(
                    agreement + weight * evidence * (sign < 0)
                )
                if weight not in results or peak > results[weight][0]:
                    mat = transform.copy()
                    mat[:, 2] += np.array(center) - 2 * r + pt
                    results[weight] = (peak, mat, sign, part)
    out = {}
    for weight, (_, mat, sign, part) in results.items():
        absent = model.body & ~part
        for width in (0, 1, 3, 5):
            support = absent.copy()
            if width and sign > 0:
                kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
                support |= cv.dilate(tip.astype("uint8"), kernel) > 0
            projected = (
                cv.warpAffine(support.astype("f"), mat, region.shape[::-1]) > 0.5
            )
            out[f"{weight}_{width}"] = projected & ~region
    return out


class CutShape(Remainder):
    def propose(self, image, region):
        return fit(image, region, self.model)


class CutInspector:
    """Refine only deep losses, retaining the replacement-object priority."""

    @classmethod
    def learn(cls, train, val, seed):
        from .silhouette_inspector import SilhouetteInspector

        model = SilhouetteInspector.learn(train, val, seed)
        if model.remainder is not None:
            model.remainder = RefinedRemainder(
                model.remainder.model, model.remainder.limits
            )
        return model


class RefinedRemainder(Remainder):
    def propose(self, image, region):
        masks = super().propose(image, region)
        if "0.5_deep" in masks:
            replacement = fit(image, region, self.model).get("0.15_1")
            if replacement is not None and replacement.any():
                masks["0.5_deep"] = replacement
        return masks
