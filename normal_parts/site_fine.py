"""Measure compact responses at double the spatial resolution."""

import numpy as np
from scipy.ndimage import uniform_filter

from .grid_context import describe


def fine(image):
    return describe(image, 32)


def strength(grids):
    """Average over contiguous neighborhoods and over the full picture."""
    local = uniform_filter(grids, size=(1, 3, 3))[:, 1:-1, 1:-1]
    return np.stack((grids.max((1, 2)), local.max((1, 2)), grids.mean((1, 2))), axis=1)


def supplement(prior, grids, n, index, ratio=0.5):
    """Only raise a new warning if it beats all normal validation scores."""
    import cv2 as cv

    if n < 2 or n >= len(grids) or not np.isfinite(grids).all():
        raise ValueError("Invalid normal controls or responses")
    scores = strength(grids)[:, index]
    limit = scores[:n].max()
    for mask, grid, score in zip(prior, grids[n:], scores[n:], strict=True):
        if mask.any() or score <= limit:
            yield mask
        else:
            yield cv.resize(grid, mask.shape[::-1]) > ratio * grid.max()


def coarse_scores(train, query):
    """Compute only nearest-patch evidence, without training the mismatch network."""
    from .site_match import distances
    from .site_scale import scans, standardize

    split = len(train) * 2 // 3
    held = train[split:]
    d, _, _ = distances(train[:split], np.concatenate([held, query]))
    scores = np.log1p(d.min(2).T).copy(order="C")
    return scans(standardize(scores[: len(held)], scores[len(held) :]))[:, 1]


def inspect(prior, net, train, validation, images):
    """Apply a shared fine outline only after independent coarse confirmation."""
    from .block_extent import predict
    from .block_predict import signals

    train = list(train)
    validation = list(validation)
    query = validation + list(images)
    n = len(validation)
    if len(train) <= 160 or n < 2 or len(query) <= n:
        raise ValueError("Insufficient controls or images")

    def grids(photos, fn):
        return np.stack([fn(x) for x in photos])

    coarse = coarse_scores(grids(train, describe), grids(query, describe))
    bank = grids(train[:-96], fine)
    x, _ = signals(bank[:-64], np.concatenate([bank[-64:], grids(query, fine)]))
    fields = predict(net, x[64:])
    prior = list(prior)
    for mask, candidate, score in zip(
        prior, supplement(prior, fields, n, 0), coarse[n:], strict=True
    ):
        yield candidate if score > coarse[:n].max() else mask
