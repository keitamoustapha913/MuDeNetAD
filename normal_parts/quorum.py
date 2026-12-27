"""Estimate a shared distance margin from held-out normal photographs."""

import numpy as np

from .exemplar import describe, outline, scan


def peak(group, cut):
    return max(
        (
            (max(x[1] / cut[1], x[3] / cut[3]), -j)
            for j, x in enumerate(group)
            if x[4] >= 0.5
        ),
        default=(0.0, 0),
    )


def margin_for(groups):
    if len(groups) < 2:
        raise ValueError("Need at least two validation images")
    maxima = np.array([np.max(g, axis=0)[:4] if g else np.zeros(4) for g in groups])
    # Compute the largest value excluding one photo, including all its proposals.
    order = np.argsort(maxima, axis=0, kind="stable")
    cols = np.arange(4)
    first, second = [maxima[idx, cols] for idx in order[-2:][::-1]]
    if np.any(second[[1, 3]] <= 0):
        raise ValueError("Insufficient positive validation responses")
    return max(
        [1.0]
        + [
            peak(g, np.where(order[-1] == i, second, first))[0]
            for i, g in enumerate(groups)
        ]
    )


def shared_margin(collections):
    return max(margin_for(groups) for groups in collections)


def choose(groups, cuts, margin):
    ranked = []
    for i, (group, cut) in enumerate(zip(groups, cuts, strict=True)):
        value, neg = peak(group, cut)
        ranked.append((value, -i, neg))
    value, i, j = max(ranked)
    return (-i, -j) if value > margin else None


def predict(models, margin, im, prior):
    if prior.any():
        return prior
    a = describe(im, stable=True)
    pairs = []
    cuts = []
    for nets, refs, loc, limits in models:
        pairs.extend(scan(nets, refs, a, loc))
        cuts.extend(limits)
    selection = choose([values for _, values in pairs], cuts, margin)
    if selection is None:
        return prior
    i, j = selection
    return outline(im, pairs[i][0][j][1])


def robust_margin(collections):
    """Cover eligible normal holdouts and estimate a guard from all channel maxima."""
    collections = list(collections)
    observed = shared_margin(collections)
    gaps = []
    for groups in collections:
        maxima = np.asarray(
            [np.max(group, axis=0)[[1, 3]] if group else [0.0, 0.0] for group in groups]
        )
        second, first = np.sort(maxima, axis=0)[-2:]
        gaps.extend(first / second)
    lower, upper = np.percentile(gaps, [25, 75])
    return max(observed, min(max(gaps), upper + 1.5 * (upper - lower)))


def learn(collections, seed):
    """Fit one scanner pair per product and calibrate using only normal images."""
    from .exemplar import fit_with_validation

    models = {}
    groups = []
    for name, (sampled, validation) in collections.items():
        model, normal = fit_with_validation(sampled, validation, seed)
        models[name] = [model]
        groups.extend(normal)
    return models, robust_margin(groups)
