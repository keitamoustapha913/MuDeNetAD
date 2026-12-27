"""Find region properties that are stable only when seen together."""

import numpy as np
from scipy.linalg import eigh

from .site_balance import halves


def measure(train, q, mask, n, seed):
    x = train[:, mask]
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clip(1)
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(len(mean), 128)).astype("f") / np.sqrt(len(mean))
    bias = rng.uniform(-np.pi, np.pi, 128).astype("f")
    directions = halves(mask).numpy()

    def features(x):
        return np.cos(((x - mean) / std).clip(-5, 5) @ mat + bias).astype("f")

    z = features(x)
    total = z.mean(1)
    parts = (directions @ z) / mask.sum()

    def var(a):
        v = a - a.mean(0)
        return v.T @ v / len(v)

    intact = var(total)
    independent = np.mean(
        [var(p) + var(total - p) for p in parts.transpose(1, 0, 2)], 0
    )
    ridge = (
        np.eye(len(bias)) * np.trace(intact) / len(bias) * 0.01
        + np.eye(len(bias)) * 1e-8
    )
    _, weights = eigh(independent, intact + ridge)
    a = features(q[:, mask]) @ weights[:, -8:]
    t = a.mean(1)
    left = (directions @ a[:n]) / mask.sum()
    right = t[:n, None] - left
    gain = (left.var(0) + right.var(0)).mean(0) / t[:n].var(0).clip(1e-6)
    diff = np.abs(t - np.median(t[:n], axis=0))
    return gain, diff[n:] / diff[:n].max(0).clip(0.001)


def confirmed(records, minimum=2):
    # An out-of-range property at either start protects the original warning.
    tests = [
        np.asarray(z)[:, np.asarray(g) >= minimum]
        for s in ("42", "7")
        for g, z in records[s]
    ]
    joined = np.concatenate(tests, axis=1)
    if not joined.shape[1]:
        return np.ones(len(joined), bool)
    return (joined > 1).any(1)


def action(prior, minimum, conserved, local, presence, method="joint"):
    if method not in ("balance", "presence", "regional", "clear", "joint"):
        raise ValueError("Unknown confirmation check")
    if prior < minimum or not prior:
        return "keep"
    if method != "presence" and conserved:
        return "keep"
    if method != "regional" and local > 1:
        return "keep"
    if method == "balance" or max(presence) <= 1.5:
        return "clear"
    if method == "joint" and min(presence) > 4:
        return "replace"
    return "keep"


def inspect(train, val, photos, prior, seed):
    if int(seed) not in (42, 7):
        raise ValueError("Expected seed 42 or 7")
    import cv2 as cv

    from .discovery import appearance_modes
    from .site_density import regions
    from .site_hide import describe as thumbnail
    from .site_mix import describe
    from .site_outlier import measure as outlier
    from .site_presence import propose
    from .site_route import discover_route

    if (
        discover_route(train, val)[0] != "spatial"
        or len(np.unique(appearance_modes(np.stack([thumbnail(im) for im in train]))))
        != 1
    ):
        yield from prior
        return
    x = np.stack([describe(im) for im in train])
    masks = regions(x)
    if len(masks) < 2:
        yield from prior
        return
    q = np.stack([describe(im) for batch in (val, photos) for im in batch])
    n = len(val)
    minimum = min(m.mean() for m in masks)
    records = {}
    presence = []
    for s in (42, 7):
        records[str(s)] = [
            (g.round(5), v.round(5)) for g, v in (measure(x, q, m, n, s) for m in masks)
        ]
        scores, fields = propose(x, q, n, masks, s)
        presence.append(scores[n:, 1])
        if s == int(seed):
            lost = fields[:, 1]
    peaks = outlier(x, q, n, int(seed), masks).max((1, 2)).astype(float).round(5)
    for old, c, p, v, f in zip(
        prior, confirmed(records), peaks, np.stack(presence, 1), lost, strict=True
    ):
        choice = action(old.sum(), old.size * minimum, c, p, v)
        if choice == "clear":
            yield np.zeros_like(old)
        elif choice == "replace":
            yield cv.resize(f, old.shape[::-1]) > 0.5
        else:
            yield old
