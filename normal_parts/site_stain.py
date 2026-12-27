"""Refine local color warnings using agreement before and after smoothing."""

import cv2 as cv
import numpy as np

from .color_distance import ColorCore
from .colour_support import Support
from .constellation import chroma
from .site_route import discover_route
from .site_tip import typical_area


def learn(train, val):
    route, pop, _ = discover_route(train, val)
    if route != "stationary":
        return None
    level = np.median(
        [cv.threshold(chroma(im), 0, 1, cv.THRESH_OTSU)[0] for im in train]
    )
    area = typical_area(train, level, pop.count)
    raw = ColorCore.learn(train, val)
    if raw is None or area is None:
        return None
    return area, raw, Support(train, val, seeds=())


def predict(fit, im):
    _, raw, smooth = fit
    candidate = smooth.options(im)["color"]
    core = raw.masks(im)["quarter"]
    return candidate, int(core.sum()), int((candidate & core).sum())


def accept(old, area, size, core, common, threshold=0.75):
    return 0 < 1.25 * size < old < 1.5 * area and 2 * common >= threshold * (
        size + core
    )


def inspect(train, val, photos, prior):
    fit = learn(train, val)
    for im, old in zip(photos, prior, strict=True):
        if fit is not None and old.any():
            mask, core, common = predict(fit, im)
            if accept(old.sum(), fit[0], mask.sum(), core, common):
                yield mask
                continue
        yield old
