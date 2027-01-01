"""Find coherent gradient directions along a learned internal boundary."""

import cv2 as cv
import numpy as np

from context_density import project
from normal_parts.mobile_parts import gray_grid


def derivatives(x):
    return [cv.Sobel(x, cv.CV_32F, i, 1 - i) for i in (0, 1)]


def edges(patterns):
    out = []
    for _, weight, mask in patterns:
        filled = weight / weight.max()
        hole = filled * (~mask)
        if not hole.any():
            continue
        dy, dx = derivatives(-cv.GaussianBlur(hole, (5, 5), 1))
        total = cv.magnitude(dx, dy).sum()
        if total > 0:
            out.append((dy / total, dx / total, mask))
    return out


def search_edges(patterns, image):
    view = gray_grid(image)
    dy, dx = derivatives(view)
    scale = np.sqrt(dx**2 + dy**2 + 20**2)
    dx /= scale
    dy /= scale
    best = -np.inf
    region = np.zeros(view.shape, bool)
    for ky, kx, mask in patterns:
        if np.any(np.array(view.shape) < mask.shape):
            continue
        field = cv.matchTemplate(dx, kx, cv.TM_CCORR) + cv.matchTemplate(
            dy, ky, cv.TM_CCORR
        )
        _, score, _, (x, y) = cv.minMaxLoc(field)
        if score > best:
            best = score
            region[:] = False
            region[y : y + len(mask), x : x + len(mask)] = mask
    return best, project(region, image.shape[:2])
