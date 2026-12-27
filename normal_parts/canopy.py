"""Whole-image compatibility with optional position-specific normal expectations."""

import numpy as np

from .annulus import bands, outline
from .rind import field, fit
from .sieve import regions


def describe(im, *, stable=False):
    grid = np.ones(im[::4, ::4].shape[:2], bool)
    return bands(im, grid, stable=stable).reshape(*grid.shape, 30)


def bank(images, *, stable=False):
    rng = np.random.default_rng(42)
    samples = []
    positions = []
    total = squares = None
    for im in images:
        a = describe(im, stable=stable).reshape(-1, 30)
        center = a[:, :10].astype("d")
        if total is None:
            total = np.zeros_like(center)
            squares = np.zeros_like(center)
        total += center
        squares += center**2
        idx = rng.integers(len(a), size=1024)
        samples.append(a[idx])
        positions.append(idx)
    if len(samples) < 2:
        raise ValueError("Need at least two normal images")

    def moments(first, second, n):
        mu = first / n
        return np.column_stack([mu, np.sqrt(np.maximum(0, second / n - mu**2))]).astype(
            "f"
        )

    loc = moments(total, squares, len(samples))
    rows = np.concatenate(samples)
    idx = np.concatenate(positions)
    # A sampled training patch must not contribute to its own expectation.
    center = rows[:, :10].astype("d")
    context = moments(total[idx] - center, squares[idx] - center**2, len(samples) - 1)
    return np.column_stack([rows, context]), loc


def train(rows, seed, spatial):
    return fit(rows if spatial else rows[:, :30].copy(), (seed,), 20)


def propose(net, features, loc=None):
    if loc is not None:
        features = np.dstack([features, loc.reshape(*features.shape[:2], 20)])
    return regions(field(net, features))


def summary(x):
    return x[:5]


def predict(net, loc, cut, im, prior, rule):
    if prior.any():
        return prior
    opts = propose(net, describe(im), loc)
    j = rule([summary(x) for x, _ in opts], cut)
    return prior if j is None else outline(im, opts[j][1])


def calibrate(groups):
    a = np.asarray([row for group in groups for row in group])
    if not a.size:
        raise ValueError("No validation proposals")
    if a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Invalid normal regions")
    return np.maximum(a.max(0), 1e-6)


def rank(rows, cut, mode="spread"):
    if not rows:
        return None, 0.0
    z = np.asarray(rows) / cut
    if mode == "spread":
        scores = np.minimum(z[:, 0], z[:, 4])
    elif mode == "peak":
        scores = z[:, 1]
    elif mode == "mass":
        scores = z[:, 0]
    elif mode == "average":
        scores = z[:, 2]
    elif mode == "confirmed":
        scores = np.minimum(z[:, 0], np.maximum(z[:, 1], z[:, 2]))
    else:
        raise ValueError(mode)
    j = int(scores.argmax())
    return j, float(scores[j])


def select(rows, cut, mode="spread", margin=1.4):
    j, value = rank(rows, cut, mode)
    return j if value > margin else None


def allocate(focused, wide, local_count=3):
    """Split a five-region budget by within-model rank, borrowing unused slots."""
    if not 0 <= local_count <= 5:
        raise ValueError("Invalid budget")
    left = min(len(focused), max(local_count, 5 - len(wide)))
    return list(focused[:left]) + list(wide[: 5 - left])


def candidate_masks(im, focused_nets, sub, wide_net, loc, local_count=3):
    """Return up to five proposed masks in rank order within each source."""
    from .sieve import describe as focused_regions

    features = describe(im)
    focused = focused_regions(focused_nets, sub, features[sub])
    wide = propose(wide_net, features, loc)
    return [outline(im, m) for _, m in allocate(focused, wide, local_count)]
