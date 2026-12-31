"""Find unusual local color changes of either sign in a discovered material."""

import cv2 as cv
import numpy as np

from .material_marks import WIDE_CANDIDATES, sample


def contrast(image, area):
    """Measure deviations along all color directions relative to this surface."""
    score = np.zeros(area.shape, "f")
    if area.sum() < 2:
        return score
    pixels = image.astype("f")
    delta = cv.GaussianBlur(pixels, (0, 0), 3) - cv.GaussianBlur(pixels, (0, 0), 9)
    vectors = delta[area].astype(float)
    precision = np.linalg.pinv(np.cov(vectors.T), hermitian=True, rcond=1e-6)
    score[area] = np.sum((vectors @ precision) * vectors, axis=1)
    return score


def proposals(image, region):
    score = contrast(image, region[0])
    peaks = (score > 0) & (score == cv.dilate(score, np.ones((9, 9), "B")))
    y, x = np.where(peaks)
    order = np.argsort(-score[y, x], kind="stable")[:WIDE_CANDIDATES]
    result = []
    for i in order:
        # Align the patch with the less curved axis of this local maximum.
        a, b = int(x[i]), int(y[i])
        frame = (a, b, 0.0)
        if 0 < a < score.shape[1] - 1 and 0 < b < score.shape[0] - 1:
            block = score[b - 1 : b + 2, a - 1 : a + 2]
            diff = block[1, 0] + block[1, 2] - block[0, 1] - block[2, 1]
            cross = (block[2, 2] + block[0, 0] - block[0, 2] - block[2, 0]) / 2
            frame = (a, b, float(np.arctan2(cross, diff) / 2))
        result.append((frame, sample(image, frame)[24:57]))
    return result
