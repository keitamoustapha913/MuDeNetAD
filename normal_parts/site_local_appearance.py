"""Estimate joint variation of color and texture at each image location."""

import cv2 as cv
import numpy as np


def patches(image):
    small = cv.resize(image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
    b, g, r = cv.split(small.astype("f"))
    mean = (b + g + r) / 3
    texture = cv.blur(abs(mean - cv.blur(mean, (3, 3))), (3, 3))
    return np.dstack([mean, 2 * (r - g), 2 * (g - b), 2 * texture])


def fit(train):
    data = np.stack([patches(image) for image in train[::4]])
    mean = data.mean(0)
    centered = data - mean
    cov = np.einsum("nhwi,nhwj->hwij", centered, centered) / len(data)
    return mean, np.linalg.inv(cov + np.eye(4, dtype="f") * 16)


def score(image, model):
    mean, precision = model
    diff = patches(image) - mean
    distance = np.einsum("hwi,hwij,hwj->hw", diff, precision, diff)
    return cv.blur(np.sqrt(distance.clip(0)), (3, 3))


def components(field, limit):
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(field > limit))
    return labels, stats[1:, -1]


def calibrate(fields):
    limit = np.percentile(fields, 99.9)
    area = max(components(field, limit)[1].max(initial=0) for field in fields)
    return limit, area


def predict(field, limit, area, shape):
    labels, sizes = components(field, limit)
    ids = np.flatnonzero(sizes > area) + 1
    mask = np.isin(labels, ids).astype("B")
    return cv.resize(mask, shape[::-1], interpolation=cv.INTER_NEAREST) > 0


def supplement(rows, paths, images, model, thresholds, truth):
    """Fill blank warnings, reading reference masks only after prediction."""
    result = rows.copy()
    for i, (image, path) in enumerate(zip(images, paths, strict=True)):
        blank = rows[i, :, 0] == 0
        if not blank.any():
            continue
        mask = predict(score(image, model), *thresholds, image.shape[:2])
        if mask.any():
            target = truth(path, image.shape[:2])
            if not np.all(rows[i, :, 1] == target.sum()):
                raise ValueError("Reference area changed during review")
            result[i, blank] = [mask.sum(), target.sum(), (mask & target).sum()]
    return result
