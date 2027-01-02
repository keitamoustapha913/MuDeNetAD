"""Find unusually solid silhouettes among repeated colorful components."""

import cv2 as cv
import numpy as np

from .shared_field_regions import resize
from .shared_mobile_sites import chroma, objects


def shapes(im, cut):
    body = resize(chroma(im) > cut, im.shape[:2])
    _, sizes, labels, ids = objects(body.astype("B"))
    for size, index in zip(sizes, ids, strict=True):
        mask = labels == index
        contours, _ = cv.findContours(
            mask.astype("B"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        contour = max(contours, key=cv.contourArea)
        hull = cv.contourArea(cv.convexHull(contour))
        if hull:
            yield size, cv.contourArea(contour) / hull, mask


def learn(images, cut):
    measurements = [
        (size, ratio) for im in images for size, ratio, _ in shapes(im, cut)
    ]
    sizes, ratios = zip(*measurements, strict=True)
    return int(min(sizes)), int(max(sizes)), float(max(ratios))


def unusual(im, cut, limits, count, surplus=True):
    low, high, limit = limits
    parts = list(shapes(im, cut))
    result = np.zeros(im.shape[:2], bool)
    if surplus and len(parts) <= count:
        return result
    for size, ratio, mask in parts:
        if low <= size <= high and ratio > limit:
            result |= mask
    return result
