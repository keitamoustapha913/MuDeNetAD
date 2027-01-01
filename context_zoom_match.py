"""Use learned scale templates to check candidate identity and refine outlines."""

import cv2 as cv
import numpy as np

from context_density import project
from normal_parts.mobile_parts import gray_grid


def templates(data):
    _, tiles, mask = data
    median = np.median(tiles, 0)
    out = []
    for size in range(round(len(mask) * 1.5), round(len(mask) * 3.2) + 1, 2):
        pattern = cv.resize(median, (size, size))
        support = cv.resize(mask.astype("f"), (size, size)) > 0.5
        out.append((pattern, support))
    return out


def match(bank, im):
    field = gray_grid(im)
    best = -np.inf
    region = np.zeros(field.shape, bool)
    for pattern, support in bank:
        if np.any(np.array(pattern.shape) > field.shape):
            continue
        scores = cv.matchTemplate(field, pattern, cv.TM_CCOEFF_NORMED)
        _, v, _, (x, y) = cv.minMaxLoc(scores)
        if v > best:
            best = v
            region[:] = False
            region[y : y + len(pattern), x : x + len(pattern)] = support
    return best, project(region, im.shape[:2])
