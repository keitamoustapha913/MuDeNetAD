"""Identify unusual concentrations of colors in learned material regions."""

import cv2 as cv
import numpy as np

from . import change_regions
from .surface_coherence import region


def differences(im):
    b, g, r = cv.split(im.astype("int16"))
    return b - g, g - r, r - b


def tails(hist):
    total = hist.sum()
    if not total:
        return []
    ranks = np.array([0.001, 0.005, 0.01, 0.99, 0.995, 0.999]) * total
    values = np.searchsorted(hist.cumsum(), ranks) - 255
    return sorted({(int(x), j >= 3) for j, x in enumerate(values)})


def fields(im, part, limits):
    for axis, bounds in zip(differences(im), limits, strict=True):
        for value, upper in bounds:
            selected = part & ((axis >= value) if upper else (axis <= value))
            peak = cv.boxFilter(
                selected.astype("B"),
                cv.CV_32S,
                (17, 17),
                normalize=False,
                borderType=cv.BORDER_CONSTANT,
            ).max()
            yield selected, (selected.sum(), peak)


def learn(train, valid, area):
    crop = region(area)
    part = area[crop]
    hist = np.zeros((3, 511), "int64")
    for im in train:
        for h, a in zip(hist, differences(im[crop]), strict=True):
            h += np.bincount(a[part] + 255, minlength=511)
    limits = [tails(h) for h in hist]
    caps = np.max(
        [
            [values for _, values in fields(im[crop], part, limits)]
            for batch in (train, valid)
            for im in batch
        ],
        axis=0,
    )

    def proposals(im, audit):
        signals = [[] for _ in range(3 if audit else 1)]
        for (selected, values), cap in zip(
            fields(im[crop], part, limits), caps, strict=True
        ):
            frequent, dense = np.greater(values, cap)
            if frequent and dense:
                signals[0].append(selected)
            if audit:
                if frequent:
                    signals[1].append(selected)
                if dense:
                    signals[2].append(selected)
        return [outline(v, part) for v in signals]

    return crop, proposals


def outline(signals, part):
    if not signals:
        return np.zeros_like(part)
    votes = cv.blur(np.mean(signals, axis=0, dtype="f"), (7, 7))
    _, mask = cv.threshold(np.uint8(votes * 255), 0, 1, cv.THRESH_OTSU)
    return part & (mask > 0)


def fit(train, valid, *, areas=None, audit=False):
    if min(len(train), len(valid)) < 5:
        return None
    if areas is None:
        areas = change_regions.stable(train)
    areas = [a for a in areas if a.any()]
    if len(areas) < 2:
        return None
    models = [learn(train, valid, a) for a in areas]

    def predict(im, prior):
        if prior.any():
            return (prior, prior, prior) if audit else prior
        outputs = [prior.copy() for _ in range(3 if audit else 1)]
        for crop, fn in models:
            for out, mask in zip(outputs, fn(im, audit), strict=True):
                out[crop] |= mask
        return tuple(outputs) if audit else outputs[0]

    return predict
