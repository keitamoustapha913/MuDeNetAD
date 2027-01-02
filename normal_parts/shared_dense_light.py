"""Estimate additive lighting changes from the least variable healthy locations."""

import numpy as np

from .shared_dense_attention import describe
from .shared_dense_identity import palette
from .shared_dense_regions import indices
from .shared_dense_tones import kernel, main, maps, width


def offsets(train, images):
    ref = train.mean(0)
    var = train.var(0).sum(-1)
    stable = var <= np.quantile(var, 0.25)
    return np.median(images[:, stable] - ref[stable], axis=1)[:, None, None, :]


def compare(labels, train, images, nvalid, seed):
    areas = indices(labels)
    x = np.concatenate((train, np.stack(images)))
    shift = offsets(train, x)
    result = {}
    for mode, delta in [("gray", shift.mean(-1, keepdims=True)), ("color", shift)]:
        fixed = np.clip(x - delta, -1, 1)
        centers = palette(fixed[: len(train)], seed)
        bank, hist = describe(fixed[: len(train)], centers, areas=areas)
        observed, query = describe(fixed[len(train) :], centers, areas=areas)
        for tag, factor in [("hard", 0), ("half", 0.5)]:
            result[f"{mode}_{tag}"] = maps(
                bank,
                hist,
                observed,
                query,
                areas,
                kernel(centers, width(centers) * factor),
            )
    return result, None


if __name__ == "__main__":
    main(compare)
