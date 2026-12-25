"""Spatially coherent repetitions inside a learned area of motion."""

import cv2 as cv
import numpy as np
from scipy.fft import rfft2


def response(image, box, ceiling):
    """Pool power at a common frequency and orientation across neighboring patches."""
    left, top, width, height = box
    if min(width, height) <= 64:
        return 0, None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    detail = gray - cv.GaussianBlur(gray, (15, 15), 3)
    y, x = np.mgrid[top + 32 : top + height - 32 : 8, left + 32 : left + width - 32 : 8]
    keep = cv.dilate(gray, np.ones((23, 23), "uint8"))[y, x] < ceiling
    if not keep.any():
        return 0, None
    patches = np.lib.stride_tricks.sliding_window_view(detail, (32, 32))[
        y[keep] - 16, x[keep] - 16
    ]
    window = np.hanning(32).astype("f")
    tapered = patches * np.outer(window, window)
    fy, fx = np.mgrid[-16:16, 0:17]
    radius = np.hypot(fy, fx)
    band = (radius >= 4) & (radius <= 9)
    power = np.abs(rfft2(tapered)[:, fy[band], fx[band]]) ** 2
    # Regularize weak responses in nearly uniform patches.
    grid = np.zeros((*x.shape, power.shape[1]), "f")
    grid[keep] = power / ((tapered**2).sum((1, 2))[:, None] + 5500)
    pooled = cv.boxFilter(grid, -1, (5, 5), borderType=cv.BORDER_CONSTANT)
    i, j, k = np.unravel_index(pooled.argmax(), pooled.shape)
    score = float(pooled[i, j, k])
    if score <= np.finfo(np.float32).eps:
        return 0, None
    channel = grid[:, :, k]
    near = np.s_[max(i - 2, 0) : i + 3, max(j - 2, 0) : j + 3]
    strongest = channel[near].max()
    mask = np.zeros(gray.shape, "uint8")
    for point in zip(
        x[channel >= 0.35**2 * strongest], y[channel >= 0.35**2 * strongest]
    ):
        cv.circle(mask, point, 11, 1, -1)
    _, labels = cv.connectedComponents(mask)
    seed = labels[y[near], x[near]].flat[channel[near].argmax()]
    return score, labels == seed
