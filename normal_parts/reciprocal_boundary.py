"""Estimate the offset between a learned interior and the visible body boundary."""

import cv2 as cv
import numpy as np


def profile(side, mask, radius):
    """Average gradient magnitude by distance from the predicted interior."""
    if mask is None or not mask.any() or mask.all():
        return None
    gray = cv.cvtColor(side, cv.COLOR_BGR2GRAY).astype("f")
    blurred = cv.GaussianBlur(gray, (3, 3), 0)
    gradient = np.hypot(
        cv.Sobel(blurred, cv.CV_32F, 1, 0), cv.Sobel(blurred, cv.CV_32F, 0, 1)
    )
    outside = np.uint8(~mask)
    distance = cv.distanceTransform(outside, cv.DIST_C, 3).astype(int)
    # Include the inner edge as the no-expansion alternative.
    interior = cv.erode(mask.astype("uint8"), np.ones((3, 3), "uint8"))
    keep = (interior == 0) & (distance <= radius)
    rings = distance[keep]
    counts = np.bincount(rings, minlength=radius + 1)
    if not counts.all():
        return None
    return np.bincount(rings, weights=gradient[keep], minlength=radius + 1) / counts


def offset(profiles):
    """Use a shared healthy peak, abstaining at an unresolved outer maximum."""
    if not profiles:
        return 0
    mean = np.mean(profiles, axis=0)
    peak = int(mean.argmax())
    return peak if peak < len(mean) - 1 else 0


def expand(regions, radius):
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), "uint8")
    return {
        i: cv.dilate(mask.astype("uint8"), kernel) > 0 for i, mask in regions.items()
    }
