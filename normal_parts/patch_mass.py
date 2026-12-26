"""Measure sustained evidence within connected regions of unlikely patches."""

import cv2 as cv
import numpy as np


def regions(detector, image):
    field = detector.fields(image)["both"]
    base = detector.patches.baseline
    score = field - base
    count, labels = cv.connectedComponents(np.uint8(field > 0.5 * base))
    positive = score.clip(0)
    mass = np.bincount(labels.ravel(), weights=positive.ravel(), minlength=count)
    peak = np.zeros(count)
    np.maximum.at(peak, labels, positive)
    mass[0] = peak[0] = 0
    return labels, {"peak": peak, "mass": mass, "joint": np.sqrt(peak * mass)}


def project(labels, values, limit, shape):
    selected = np.uint8(values[labels] > limit)
    return cv.resize(selected, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
