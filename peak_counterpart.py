"""Look for similar patches elsewhere in a photograph and in healthy examples."""

import cv2 as cv
import numpy as np


def distances(image, bank, y, x, radius=4):
    size = 2 * radius + 1
    if radius < 1 or min(image.shape[:2]) < 2 * size or bank.shape[1:] != image.shape:
        raise ValueError("Invalid reference geometry")
    top = max(0, min(int(y) - radius, image.shape[0] - size))
    left = max(0, min(int(x) - radius, image.shape[1] - size))
    box = np.s_[top : top + size, left : left + size]
    patch = image[box]
    field = cv.matchTemplate(image, patch, cv.TM_SQDIFF)
    field[
        max(0, top - size + 1) : top + size, max(0, left - size + 1) : left + size
    ] = np.inf
    elsewhere = np.sqrt(max(0.0, float(field.min())) / patch.size)
    delta = bank[:, box[0], box[1]] - patch
    reference = np.sqrt(np.square(delta).mean(axis=(1, 2, 3)).min())
    return float(elsewhere), float(reference)


def responses(image, bank, field, y, x):
    peer, reference = np.array(
        [distances(image, bank, i, j) for i, j in zip(y, x, strict=True)]
    ).T
    strength = field[y, x]
    return {
        "position": strength,
        "peer": strength * peer,
        "reference": strength * reference,
        "joint": strength * np.minimum(peer, reference),
    }
