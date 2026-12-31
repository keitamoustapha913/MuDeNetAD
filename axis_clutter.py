"""Recover a regular lattice when one strong peak interrupts the sequence."""

import math

import numpy as np
from scipy.signal import find_peaks

from recurring_axes import periodic_peaks


def consensus(profile, *, support=1):
    clean = periodic_peaks(profile)
    if clean is not None:
        return clean
    peaks, props = find_peaks(profile, prominence=0, distance=support)
    order = peaks[np.argsort(-props["prominences"])]
    # Divide a fixed search budget between candidate counts and omitted peaks.
    best = None
    gain = 0.0
    for n in range(4, len(order)):
        selected = np.sort(order[: n + 1])
        for skip in range(n + 1):
            chosen = np.delete(selected, skip)
            span = int(chosen[-1] - chosen[0])
            ideal = np.linspace(*chosen[[0, -1]], n)
            error = max(abs(chosen - ideal))
            width = (2 * error + 1) / span
            if width >= 1 / (n - 1):
                continue
            score = math.lgamma(n - 1) + (n - 2) * math.log(width)
            budget = math.log(0.05 / ((n - 3) * (n - 2) * (n + 1)))
            if budget - score > gain:
                best, gain = chosen, budget - score
    return best


def refine_local(profile, axis):
    if axis is None:
        return None
    # Keep a reflection halfway between two lines outside both search windows.
    radius = max(1, int(np.min(np.diff(axis))) // 4)
    centers = []
    for p in axis:
        start = max(0, p - radius)
        centers.append(start + np.argmax(profile[start : p + radius + 1]))
    return np.array(centers)


def patch_consensus(profile):
    """Treat peaks from one five-pixel receptive field as a single response."""
    return consensus(profile, support=5)


def confirm(axis, profile):
    """Reject inferred boundaries without a second estimate from raw brightness."""
    if axis is None:
        return None
    direct = consensus(profile)
    if direct is None or len(direct) != len(axis):
        return None
    if np.max(abs(axis - direct)) > np.min(np.diff(axis)) / 4:
        return None
    return axis
