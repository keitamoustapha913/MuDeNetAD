"""Measure fine brightness within each neurally assigned position."""

import cv2 as cv
import numpy as np

from .shared_site_edits import crops


def brightness(image, boxes):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f") / 255
    patches = []
    for box, inside in boxes:
        y, x = box
        crop = gray[2 * y.start : 2 * y.stop, 2 * x.start : 2 * x.stop]
        support = cv.resize(
            inside.astype("B"), crop.shape[::-1], interpolation=cv.INTER_NEAREST
        )
        patches.append(cv.resize(crop * support, (64, 64), interpolation=cv.INTER_AREA))
    return np.stack(patches)


def features(material, boxes, detail, mode):
    mask = crops(material, boxes)
    # Keep all four samples in each 2x2 square as separate input channels.
    planes = (
        detail.reshape(len(boxes), 32, 2, 32, 2)
        .transpose(0, 2, 4, 1, 3)
        .reshape(len(boxes), 4, 32, 32)
    )
    if mode == "control":
        planes = np.zeros_like(planes)
    elif mode == "mean":
        planes = np.broadcast_to(planes.mean(1, keepdims=True), planes.shape)
    elif mode == "foreground":
        planes = planes * mask[:, None]
    elif mode != "fine":
        raise ValueError(mode)
    return np.concatenate([mask[:, None], planes], axis=1)
