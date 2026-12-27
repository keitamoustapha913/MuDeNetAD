"""Estimate local variations and test spatially supported evidence at three scales."""

import cv2 as cv
import numpy as np


def background(train):
    mean = np.mean(train, axis=0)
    spread = np.std(train, axis=0)
    localized = cv.blur(mean + spread, (7, 7))
    return localized


def fields(image, offset):
    evidence = image - offset
    return np.stack([cv.blur(evidence, (k, k)) for k in (3, 7, 15)])


def calibrate(images, offset):
    peaks = np.stack([fields(im, offset).max((1, 2)) for im in images])
    return np.maximum(peaks.max(0), 1e-6)


def segment(image, offset, limits, shape, *, multi):
    ratios = fields(image, offset) / limits[:, None, None]
    strongest = np.max(ratios, axis=0) if multi else ratios[0]
    if strongest.max() <= 1:
        return np.zeros(shape, bool)
    support = (image - offset) > 0.4 * limits[0]
    _, labels = cv.connectedComponents(support.astype("uint8"))
    active = np.unique(labels[strongest > 1])
    selected = np.isin(labels, active[active > 0])
    return (
        cv.resize(selected.astype("f"), shape[::-1], interpolation=cv.INTER_LINEAR)
        > 0.5
    )
