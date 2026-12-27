"""Combine weak endpoint evidence with a shortage of segmented material."""

import numpy as np

from .mobile_agreement import measure


def floor(cal, mode="full"):
    if not len(cal) or not np.isfinite(cal).all() or min(cal) <= 0:
        raise ValueError("Invalid normal areas")
    if mode == "fence":
        q1, q3 = np.quantile(cal, [0.25, 0.75])
        return q1 - 1.5 * (q3 - q1)
    return min(cal)


def accept(weak, total, limit, prior, mode="full"):
    if weak >= 0 or prior >= limit:
        return False
    if mode == "weak":
        return True
    if mode == "empty" and prior:
        return False
    # Even if the entire existing warning accounted for missing material,
    # would the visible area still fall short of every normal example?
    if mode == "full":
        return total + prior < limit
    return total < limit


def predict(model, space, image, prior, weak, limit):
    if weak >= 0 or prior.sum() >= limit:
        return prior
    total = measure(model, image)[0]["total"]
    if accept(weak, total, limit, prior.sum()):
        return space.extract(image)[0]
    return prior
