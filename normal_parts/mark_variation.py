"""Generate variable marks without observing defect images or their annotations."""

import cv2 as cv
import numpy as np


def variations(area, images, *, seed=815):
    """Match the two training views per photo in the fixed arc experiment."""
    rng = np.random.default_rng(seed)
    centers = np.argwhere(cv.erode(area.astype("B"), np.ones((51, 51), "B")))
    if not len(centers):
        return
    for image in images:
        center = tuple(centers[rng.integers(len(centers))][::-1])
        mask = np.zeros(area.shape, "B")
        angle = int(rng.integers(360))
        if rng.random() < 0.5:
            axes = tuple(rng.integers(4, 17, size=2))
            cv.ellipse(mask, center, axes, angle, 0, 360, 1, -1)
        else:
            axes = tuple(rng.integers(8, 21, size=2))
            path = cv.ellipse2Poly(
                center, axes, angle, 0, int(rng.integers(45, 170)), 5
            )
            cv.polylines(mask, [path], False, 1, int(rng.integers(2, 9)))
        weight = cv.GaussianBlur(mask.astype("f"), (0, 0), rng.uniform(0.6, 2.0))[
            ..., None
        ]
        gray = rng.uniform(30, 120)
        blend = weight * rng.uniform(0.35, 1.0)
        paint = image * (1 - blend) + gray * blend
        shade = image * (1 - weight * rng.uniform(0.15, 0.65))
        yield np.rint(paint).astype("B"), np.rint(shade).astype("B"), mask
