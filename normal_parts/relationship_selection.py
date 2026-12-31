"""Discover reciprocal links by exchanging descriptors of normal parts."""

import numpy as np


def evidence(prediction, valid, i, j, orders):
    """Row a and column b pair part i of photo a with part j of photo b.

    Each source predicts every target independently of the remaining inputs.
    One forward pass therefore covers every possible exchange.
    """
    ids = np.arange(len(valid))
    forward = ((prediction[:, None, i, j] - valid[None, :, j]) ** 2).sum(-1)
    backward = ((prediction[None, :, j, i] - valid[:, None, i]) ** 2).sum(-1)
    f = forward[ids, orders]
    b = backward[ids, orders]
    # Each shuffle supplies its own calibration maxima, just as the real
    # pairings do. Count exchanges that exceed both limits simultaneously.
    counts = np.array(
        [
            np.count_nonzero((forward > x) & (backward > y))
            for x, y in zip(f.max(1), b.max(1), strict=True)
        ]
    )
    # A few outliers can generate many exchanges. Require every example
    # on either side to have at least one incompatible alternative.
    conflicts = (forward > f[0].max()) & (backward > b[0].max())
    uncovered = (~conflicts.any(0)).sum() + (~conflicts.any(1)).sum()
    loss_f = f.mean(1)
    loss_b = b.mean(1)
    return (
        int(counts[0]),
        int(counts[1:].max()),
        int((loss_f[1:] <= loss_f[0]).sum()),
        int((loss_b[1:] <= loss_b[0]).sum()),
        int(uncovered),
    )


def evaluate(gains, prediction, valid, seed):
    """Compare every mutually predictive link against random assignments."""
    n, k = valid.shape[:2]
    orders = np.vstack(
        [np.arange(n)]
        + [np.random.default_rng(seed + i).permutation(n) for i in range(255)]
    )
    return {
        (i, j): evidence(prediction, valid, i, j, orders)
        for j in range(1, k)
        for i in range(j)
        if gains[i, j] > 0 and gains[j, i] > 0
    }


def select(records):
    """Require better prediction both ways and more separable conflicts."""
    return [
        (i, j)
        for (i, j), (count, baseline, ties_f, ties_b, uncovered) in records.items()
        if count > baseline and ties_f == 0 and ties_b == 0 and uncovered == 0
    ]
