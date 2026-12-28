"""Preserve local visual distance while using context to rerank likely mismatches."""

import numpy as np

from .site_agreement import Agreement, scores


def conditional(d, ids):
    selected = np.take_along_axis(d, ids, -1)
    return np.partition(selected, 3, axis=-1)[..., :4].mean(-1)


def combined(d, neighbors, nets):
    raw, _, _, _, *learned = scores(Agreement.evidence(d, neighbors), nets)
    near, far = [conditional(d, z) for z in neighbors]
    return np.stack(
        [
            raw,
            near,
            far,
            *learned,
            *[blend(raw, s) for s in learned],
            *[blend(far, s) for s in learned],
        ]
    )


def blend(base, score):
    return (rank(base) + rank(score)) / 2


def rank(x):
    from scipy.stats import rankdata

    return rankdata(x, method="average").reshape(x.shape)
