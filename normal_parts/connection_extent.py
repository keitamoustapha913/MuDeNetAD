"""Measure unsupported foreground between the two learned terminal regions."""

import cv2 as cv
import numpy as np

from .island_surplus import refine
from .linked import rectangle, supports


def extra_depth(im, layout):
    level, radius, count = layout
    boxes = supports(im, level, radius)
    if len(boxes) != count:
        return None
    depth = cv.distanceTransform(
        np.uint8(cv.cvtColor(im, cv.COLOR_BGR2GRAY) > level), cv.DIST_L2, 5
    )
    for box in boxes:
        rectangle(depth, box, 0)
    return float(depth.max())


def masks(im, layout):
    level, radius, count = layout
    boxes = supports(im, level, radius)
    if len(boxes) != count:
        return {}
    out = {}
    for j, b in enumerate(boxes):
        for f in (1.0, 0.75, 0.5):
            out[f"{j}_{f}"] = refine(im, b, level, round(f * radius))
            if f == 1.0:
                for width in (3, 5, 7):
                    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
                    out[f"{j}_erode{width}"] = (
                        cv.erode(out[f"{j}_{f}"].astype("uint8"), kernel) > 0
                    )
    return out


def extent(im, layout):
    boxes = supports(im, *layout[:2])
    if len(boxes) != 2:
        return None
    h = boxes[:, 3]
    return [extra_depth(im, layout), float(h.max() / h.min()), int(h.argmax())]


def calibrate(images, layout, turn=0):
    values = np.asarray(
        [v for im in images if (v := extent(np.rot90(im, turn), layout)) is not None]
    )
    return np.max(values[:, :2], axis=0).tolist()
