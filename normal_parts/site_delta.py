"""Learn normal local color changes at different spatial scales."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt


def codes(im):
    fine = cv.blur(im, (3, 3))
    for width in (11, 41):
        coarse = cv.blur(im, (width, width))
        d = cv.subtract(fine, coarse, dtype=cv.CV_16S)
        idx = ((d + 128) // 4).clip(0, 63)
        b, g, r = cv.split(idx)
        yield (b.astype(np.int32) * 64 + g) * 64 + r


def fit(train):
    counts = np.zeros((2, 64**3), np.int64)
    for im in train:
        for h, c in zip(counts, codes(im), strict=True):
            h += np.bincount(c.ravel(), minlength=len(h))
    if not counts.any():
        raise ValueError("Empty training collection")
    return np.stack(
        [
            distance_transform_edt((h < 5).reshape((64,) * 3)).ravel()
            + 1 / np.sqrt(h + 1)
            for h in counts
        ]
    ).astype("f")


def fields(bank, im):
    return [cv.blur(h[c] ** 2, (7, 7)) for h, c in zip(bank, codes(im), strict=True)]


def calibrate(bank, val):
    return np.max([[f.max() for f in fields(bank, im)] for im in val], 0).clip(1e-6)


def proposals(bank, limits, im):
    a, b = fields(bank, im)
    a /= limits[0]
    b /= limits[1]
    return a, b, np.sqrt(a * b)


def contrast(im):
    x = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    return np.sqrt((cv.blur(x * x, (11, 11)) - cv.blur(x, (11, 11)) ** 2).clip(0))


def context(val):
    return np.stack(
        [cv.dilate(contrast(im), np.ones((21, 21), np.uint8)) for im in val]
    )


def evidence(ref, im, f):
    y, x = np.unravel_index(f.argmax(), f.shape)
    z = contrast(im)[y, x]
    a = ref[:, y, x]
    return (
        np.array([z, a.mean(), np.median(a), a.max(), (a >= z).mean()])
        .round(4)
        .tolist()
    )


def accept(score, stats, method="familiar"):
    observed, _, median, maximum, _ = stats
    if method == "familiar":
        return score > 1 and stats[-1] >= 0.1
    if method == "raw":
        return score > 1
    if method == "median":
        return score > 1 and observed > median
    if method == "max":
        return score > 1 and observed > maximum
    if method == "quiet":
        return score > 1 and median < 64
    raise ValueError("Unknown contrast check")


def inspect(train, val, photos, prior):
    bank = fit(train)
    val = list(val)
    limits = calibrate(bank, val)
    ref = context(val)
    for im, old in zip(photos, prior, strict=True):
        if old.any():
            yield old
            continue
        joint = proposals(bank, limits, im)[2]
        score = round(float(joint.max()), 6)
        if accept(score, evidence(ref, im, joint)):
            yield joint > 0.1 * joint.max()
        else:
            yield old
