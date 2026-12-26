"""Align normal landmark patches to a query before estimating local novelty."""

import cv2 as cv
import numpy as np

from .paired_novelty import PairedNovelty, deviations


def register(reference, query, margin=3):
    """Match the central area, ignoring unsupported border pixels after translation."""
    center = query[margin:-margin, margin:-margin]
    scores = cv.matchTemplate(reference, center, cv.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    dy, dx = y - margin, x - margin
    if scores[margin, margin] >= scores[y, x]:
        return reference
    h, w = query.shape[:2]
    result = query.copy()
    result[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)] = reference[
        max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)
    ]
    return result


def aligned_deviations(examples, query):
    delta = examples.astype("f") - query
    delta -= delta.mean((1, 2), keepdims=True)
    order = np.argsort(np.minimum(abs(delta), 40).mean((1, 2, 3)))[:24]
    aligned = np.stack([register(examples[i], query) for i in order])
    return deviations(aligned, query)


class AlignedNovelty(PairedNovelty):
    difference = staticmethod(aligned_deviations)
