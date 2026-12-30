"""Measure whether within-range appearance differences improve patch transfer."""

import numpy as np
import torch

from . import site_grid_resolution as gr
from . import site_patch_ranges as pr
from . import site_patch_specialists as sp


def distances(train, queries):
    # Accumulate in double precision to avoid cancellation on uniform surfaces.
    total = squares = 0
    for part in np.array_split(train, (len(train) + 15) // 16):
        features = pr.patch_features(part).double()
        total = total + features.sum(0)
        squares = squares + features.square().sum(0)
    mean = total / len(train)
    scale = (squares / len(train) - mean.square()).clamp_min(9).sqrt().float()
    mean = mean.float()
    return torch.cat(
        [
            ((pr.patch_features(part) - mean).abs() / scale).half()
            for part in np.array_split(queries, (len(queries) + 15) // 16)
        ]
    )


def augment(train, group):
    x, y = group
    clean, edited, masks = pr.balanced_edits(train)
    extra = distances(train[:-48], np.concatenate([clean, edited]))
    labels = torch.from_numpy(
        np.concatenate([np.zeros(clean.shape[:3], bool), masks])
    ).float()
    crops, check = gr.training_crops(extra.float().log1p(), labels, 1)
    if not torch.equal(check, y):
        raise ValueError("Expected balanced training crops in mask order")
    return torch.cat([x, crops], 1), y


def compare(sources, x, n, seed):
    if x.shape[1] != 24:
        raise ValueError("Expected 12 range and 12 distance features")
    zero = [
        (torch.cat([a[:, :12], torch.zeros_like(a[:, 12:])], 1), y) for a, y in sources
    ]
    control = x.clone()
    control[:, 12:] = 0
    a = pr.neural(zero, control, seed, slice(None))
    b = pr.neural(sources, x, seed, slice(None))
    initial = pr.alarm_seeds(x, a, n)
    extra = pr.alarm_seeds(x, b, n)
    return np.stack(
        [
            sp.grow(a, n, initial),
            sp.grow(b, n, extra),
            sp.grow(a, n, extra),
            sp.grow(b, n, initial),
            sp.grow(a, n, initial | extra),
            sp.grow(b, n, initial | extra),
        ],
        1,
    )


def unchanged(inputs, masks):
    """Fraction of edited crop pixels indistinguishable from their clean source."""
    if len(inputs) != 192 or len(masks) != 144:
        raise ValueError("Expected 48 originals and three balanced passes")
    clean = inputs[:48]
    paired = torch.cat([clean.roll(i, 0) for i in range(3)])
    different = (inputs[48:] != paired).any(1, keepdim=True)
    truth = torch.from_numpy(
        np.concatenate([np.zeros((48, *masks.shape[1:]), bool), masks])
    ).float()
    # Include the 48 controls so the seeded crop coordinates match training.
    changes = torch.cat([torch.zeros_like(different[:48]), different])
    crops, labels = gr.training_crops(changes.float(), truth, 1)
    visible = torch.nn.functional.max_pool2d(crops[48:], 5, 1, 2)[:, 0]
    by_edit = labels[48:].reshape(48, 3, -1)
    hidden = by_edit * (1 - visible.reshape_as(by_edit))
    return (hidden.sum((0, 2)) / by_edit.sum((0, 2))).numpy()


def audit(train):
    clean, edited, masks = pr.balanced_edits(train)
    query = np.concatenate([clean, edited])
    ref = train[:-48]
    w = pr.bank(42)
    ranges = pr.extract(query, w, pr.bounds(ref, w))
    extra = distances(ref, query)
    return np.stack(
        [unchanged(ranges, masks), unchanged(torch.cat([ranges, extra], 1), masks)]
    )
