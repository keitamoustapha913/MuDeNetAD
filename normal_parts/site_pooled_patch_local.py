"""Measure excess over local healthy responses before calibrating a photo alarm."""

import cv2 as cv
import numpy as np


class LocalPeaks:
    """Smooth spatial reference maps allow modest movement between photos."""

    def __init__(self, maps):
        if len(maps) < 2:
            raise ValueError("Need at least two reference maps")
        responses = np.stack(maps)
        self.center = cv.blur(responses.mean(0), (9, 9))
        spread = np.sqrt(
            np.maximum(cv.blur((responses**2).mean(0), (9, 9)) - self.center**2, 0)
        )
        self.scale = spread + np.maximum(np.median(spread, axis=(0, 1)), 0.05)

    def score(self, maps):
        return (np.stack(maps, axis=-1) - self.center) / self.scale
