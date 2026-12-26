"""Require a two-dimensional core before growing a local warning."""

import cv2 as cv
import numpy as np

from .aligned_novelty import AlignedNovelty


def supported(field, limit):
    high = np.uint8(field > limit)
    core = cv.erode(
        high, np.ones((2, 2), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0
    )
    if not core.any():
        return {}
    result = {}
    for fraction in (0.5, 1.0):
        _, labels = cv.connectedComponents(np.uint8(field > fraction * limit))
        result[fraction] = np.isin(labels, np.unique(labels[core > 0]))
    return result


class SupportedNovelty(AlignedNovelty):
    regions = staticmethod(supported)
