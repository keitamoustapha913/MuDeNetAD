"""Rescore whole-image regions by distance to normal descriptors and neural activations."""

import numpy as np
import torch

from .annulus import outline
from .canopy import describe, propose


@torch.no_grad()
def embed(model, rows):
    net, mu, sd = model[0]
    z = (torch.from_numpy(rows) - mu) / sd
    return z, net[:4](z)


def reference(model, rows):
    # Keep one in eight sampled training positions. Preserve all training images.
    width = model[0][1].numel()
    return tuple(
        (a.T.contiguous(), (a * a).sum(1)) for a in embed(model, rows[::8, :width])
    )


def nearest(x, bank):
    transposed, square = bank
    dist = square[None, :] - 2 * (x @ transposed) + (x * x).sum(1, keepdim=True)
    return dist.amin(1).clamp_min(0).sqrt().numpy()


def agreement(mask, others):
    return max(
        (np.count_nonzero(mask & m) / np.count_nonzero(mask | m) for _, m in others),
        default=0.0,
    )


def rescore(model, ref, a, loc, opts, others):
    if not opts:
        return []
    positions = []
    for _, mask in opts:
        ids = np.flatnonzero(mask)
        positions.append(
            ids[np.linspace(0, len(ids) - 1, min(len(ids), 16), dtype=int)]
        )
    indices = np.concatenate(positions)
    rows = a.reshape(-1, 30)[indices]
    if loc is not None:
        rows = np.column_stack([rows, loc[indices]])
    d = np.column_stack(
        [nearest(z, b) for z, b in zip(embed(model, rows), ref, strict=True)]
    )
    result = []
    for group, (_, mask) in zip(
        np.split(d, np.cumsum(list(map(len, positions)))[:-1]), opts, strict=True
    ):
        vals = [*group.mean(0), *group.max(0), agreement(mask, others)]
        result.append([round(float(v), 5) for v in vals])
    return result


def scan(nets, refs, a, loc):
    opts = [propose(net, a, p) for net, p in zip(nets, (None, loc), strict=True)]
    return [
        (
            opts[j],
            rescore(nets[j], refs[j], a, None if j == 0 else loc, opts[j], opts[1 - j]),
        )
        for j in range(2)
    ]


def calibrate(groups):
    values = np.asarray([item for group in groups for item in group])
    if (
        not values.size
        or values.ndim != 2
        or values.shape[1] != 5
        or not np.isfinite(values).all()
        or values.min() < 0
    ):
        raise ValueError("Invalid normal reference")
    return np.maximum(values[:, :4].max(0), 1e-6)


def select(values, cut, *, feature=1, margin=1.0, overlap=0.25):
    eligible = [
        (x[feature] / cut[feature], -j) for j, x in enumerate(values) if x[4] >= overlap
    ]
    score, neg = max(eligible, default=(0.0, 0))
    return -neg if score > margin else None


def predict(nets, refs, loc, cut, im, prior, index=0, **params):
    if prior.any():
        return prior
    opts, values = scan(nets, refs, describe(im, stable=True), loc)[index]
    j = select(values, cut, **params)
    return prior if j is None else outline(im, opts[j][1])


def joint(groups, cuts, *, features=(1, 3), margin=1.4, overlap=0.5):
    """Choose one outline across both scans, requiring their spatial agreement."""
    scores = [
        (max(x[f] / cut[f] for f in features), -i, -j)
        for i, (group, cut) in enumerate(zip(groups, cuts, strict=True))
        for j, x in enumerate(group)
        if x[4] >= overlap
    ]
    value, i, j = max(scores, default=(0.0, 0, 0))
    return (-i, -j) if value > margin else None


def combined(nets, refs, loc, cuts, im, prior, **params):
    if prior.any():
        return prior
    pairs = scan(nets, refs, describe(im, stable=True), loc)
    choice = joint([d for _, d in pairs], cuts, **params)
    if choice is None:
        return prior
    i, j = choice
    return outline(im, pairs[i][0][j][1])


def fit_with_validation(sampled_images, validation, seed):
    """Fit both scanners on every fourth normal image supplied by the caller."""
    from .canopy import bank, train

    rows, loc = bank(sampled_images, stable=True)
    nets = [train(rows, seed, spatial) for spatial in (False, True)]
    refs = [reference(net, rows) for net in nets]
    normal = [[], []]
    for im in validation:
        for store, (_, values) in zip(
            normal, scan(nets, refs, describe(im, stable=True), loc), strict=True
        ):
            store.append(values)
    return (nets, refs, loc, [calibrate(groups) for groups in normal]), normal


def learn(sampled_images, validation, seed):
    return fit_with_validation(sampled_images, validation, seed)[0]
