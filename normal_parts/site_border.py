"""Grow a compact surplus region along spatially coherent weak color evidence."""

import numpy as np

from .constellation import chroma
from .site_piece import learn, predict
from .site_route import discover_route

SETTINGS = (
    (1, 0.6),
    (0.75, 0.6),
    (0.5, 0.6),
    (0.25, 0.6),
    (0.5, 0.4),
    (0.5, 0.8),
    (0.4, 0.6),
)
DEFAULT = SETTINGS.index((0.4, 0.6))


def grow(im, mask, cut, fraction=0.4, coverage=0.6):
    y, x = np.nonzero(mask)
    if len(x) < 2:
        return mask
    _, axes = np.linalg.eigh(np.cov(x, y))
    a, b = axes[:, -1]
    h, w = mask.shape
    u, v = np.meshgrid(np.arange(w) - x.mean(), np.arange(h) - y.mean())
    along = a * u + b * v
    across = a * v - b * u
    lo, hi = np.percentile(along[mask], [1, 99])
    left, right = np.percentile(across[mask], [1, 99])
    width = right - left + 1
    support = chroma(im) > cut * fraction

    def expand(axis, other, low, high, start, end):
        valid = (other >= start) & (other <= end) & support
        for sign, bound in ((1, high), (-1, low)):
            band = sign * (axis[valid] - bound)
            for step in range(1, round(width) + 1):
                if np.count_nonzero((band > step - 1) & (band <= step)) < coverage * (
                    end - start
                ):
                    break
                if sign == 1:
                    high = bound + step
                else:
                    low = bound - step
        return low, high

    l, r = expand(across, along, left, right, lo, hi)
    bot, top = expand(along, across, lo, hi, left, right)
    return mask | (
        (across >= l - 0.5)
        & (across <= r + 0.5)
        & (along >= bot - 0.5)
        & (along <= top + 0.5)
    )


def options(model, im):
    result = predict(model, im)
    if result is None or result[0] == "partial":
        return None
    mask = result[1][4]
    return [grow(im, mask, model[0], frac, cov) for frac, cov in SETTINGS]


def inspect(train, val, photos, prior):
    route, pop, _ = discover_route(train, val)
    model = learn(train, val, pop.count) if route == "stationary" else None
    for im, old in zip(photos, prior, strict=True):
        result = predict(model, im) if model is not None else None
        if result is None or result[0] == "partial":
            yield old
        else:
            yield grow(im, result[1][4], model[0], *SETTINGS[DEFAULT])
