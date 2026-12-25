"""Reproducible development and reserved portions of each LOCO test group."""

import numpy as np


def indices(count, portion):
    order = np.random.default_rng(42).permutation(count)
    if portion == "development":
        return np.sort(order[: count // 2])
    if portion == "reserved":
        return np.sort(order[count // 2 :])
    if portion == "all":
        return np.arange(count)
    raise ValueError(portion)
