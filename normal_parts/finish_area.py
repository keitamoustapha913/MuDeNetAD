"""Validate the extent of smooth candidates on additional healthy photographs."""

import cv2 as cv
import numpy as np


def regions(field, limits):
    response = cv.blur(field, (13, 13))
    y, x = np.unravel_index(response.argmax(), response.shape)
    core = response > limits[-1]
    if not core[y, x]:
        return 0, None, None
    _, labels = cv.connectedComponents(core.astype("uint8"))
    blob = labels == labels[y, x]
    # At quarter resolution each observation already spans an 11-cell half-resolution window.
    support = cv.blur(field, (3, 3)) > 0
    _, groups = cv.connectedComponents(support.astype("uint8"))
    votes = np.bincount(groups[blob].ravel(), minlength=2)
    votes[0] = 0
    extended = (groups == votes.argmax()) if votes.max() else blob
    return int(blob.sum()), blob, extended


def expand(blob, shape, radius):
    if blob is None:
        return np.zeros(shape, bool)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return (
        cv.resize(
            cv.dilate(blob.astype("f"), kernel),
            shape[::-1],
            interpolation=cv.INTER_LINEAR,
        )
        > 0.5
    )
