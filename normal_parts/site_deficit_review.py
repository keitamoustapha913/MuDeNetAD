"""Reconcile a compact inventory deficit with a competing length warning."""

import numpy as np

from .site_correspond import embed
from .site_partial_component import candidates


def counts(compact, types, image):
    views = [np.ascontiguousarray(np.rot90(image, k)) for k in range(4)]
    rows, crops = candidates(compact, views)
    active = rows[:, :, 0] > compact.population.cutoff
    labels = (embed(compact.encoders[0][0], crops) - types.center) @ types.axis > 0
    return np.stack([(active & ~labels).sum(1), (active & labels).sum(1)], axis=1)


def review(compact, types, image, masks, prior):
    if not prior.any() or not np.array_equal(prior, masks["presence"]):
        return prior
    if not np.array_equal(masks["count"], compact.boundary):
        return prior
    free = masks["free"]
    if prior.sum() >= free.sum():
        return prior
    observed = counts(compact, types, image)
    if not np.all(observed == observed[0]):
        return prior
    difference = types.expected - observed[0]
    if difference.sum() != 1 or np.any(difference < 0):
        return prior
    return free
