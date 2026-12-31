"""Diagnostic only. Measure the best whole-group Dice using test annotations."""

import cv2 as cv
import numpy as np


def oracle(ids, truth):
    if ids.shape != truth.shape or not truth.any():
        raise ValueError("Expected aligned labels and a nonempty annotation")
    area = np.bincount(ids.ravel())
    hits = np.bincount(ids[truth], minlength=len(area))
    # At the best ratio, every included group has precision at least half the Dice.
    order = np.argsort(-(hits / area.clip(1)))
    dice = 200 * hits[order].cumsum() / (truth.sum() + area[order].cumsum())
    return float(dice.max())


def islands(labels):
    out = np.zeros_like(labels, dtype=np.int32)
    offset = 0
    for group in np.unique(labels):
        mask = labels == group
        n, index = cv.connectedComponents(mask.astype("uint8"), connectivity=4)
        out[mask] = offset + index[mask] - 1
        offset += n - 1
    return out


def evaluate(labels, truth):
    def best(grid):
        ids = cv.resize(
            grid.astype("int32"), truth.shape[::-1], interpolation=cv.INTER_NEAREST
        )
        return oracle(ids, truth)

    return [best(labels), best(islands(labels))]
