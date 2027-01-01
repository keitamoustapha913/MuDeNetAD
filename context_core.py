"""Restrict a learned motif comparison to material and internal gaps."""

import cv2 as cv
import numpy as np
from scipy.ndimage import binary_fill_holes

from context_density import project
from normal_parts.mobile_parts import gray_grid


def bank(data):
    _, _, mask = data
    body = binary_fill_holes(mask).astype("f")
    if body.sum() == mask.sum():
        return []
    out = []
    for size in range(round(len(mask) * 1.5), round(len(mask) * 4) + 1, 2):
        support = cv.resize(mask.astype("f"), (size, size))
        filled = cv.resize(body, (size, size))
        inner = filled - support
        # Contrast between material and the adjacent void removes a uniform shift.
        kernel = support / support.sum() - inner / inner.sum()
        out.append((kernel, filled / filled.sum(), support > 0.5))
    return out


def search(patterns, image):
    view = gray_grid(image)
    best = -np.inf
    region = np.zeros(view.shape, bool)
    for kernel, weight, mask in patterns:
        if np.any(np.array(view.shape) < kernel.shape):
            continue
        raw = cv.matchTemplate(view, kernel, cv.TM_CCORR)
        mean = cv.matchTemplate(view, weight, cv.TM_CCORR)
        square = cv.matchTemplate(view**2, weight, cv.TM_CCORR)
        normalized = raw / np.sqrt((square - mean**2).clip(0) + 25)
        _, score, _, (x, y) = cv.minMaxLoc(normalized)
        if score > best:
            best = score
            region[:] = False
            region[y : y + len(mask), x : x + len(mask)] = mask
    return best, project(region, image.shape[:2])
