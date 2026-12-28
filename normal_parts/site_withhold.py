"""Withhold cells that are strongly linked to the hidden cell on normal products."""

import numpy as np

from .site_attention import select
from .site_rerank import conditional


def complement(attention):
    # Exclude stronger-than-uniform links, including cells far from the target.
    n = len(attention)
    if n < 2 or attention.shape != (n, n):
        raise ValueError("Expected square attention")
    visible = ~np.eye(n, dtype=bool)
    weak = visible & (attention <= 1 / (n - 1))
    weak[~weak.any(1)] = visible[~weak.any(1)]
    return weak.astype("f")


def alternatives(profile, nets):
    weights = [
        1 - profile.mask().numpy().astype("f"),
        1 - profile.mask(2).numpy().astype("f"),
    ]
    for net in [None, *nets]:
        a = profile.weights(net) * profile.scale
        weights.append(complement(a))
    for net in nets:
        weights.append(complement(profile.weights(net, shuffle=True) * profile.scale))
    return weights


def predict(model, grid, weights):
    d = model.distances(grid)
    return np.stack([conditional(d, select(d, w)) for w in weights])
