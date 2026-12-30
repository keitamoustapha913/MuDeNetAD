"""Refine warnings with normal patches unless the whole image is unusual."""

import numpy as np
import torch

from .site_inventory_outlines import trim


def neighbors(train, query, k=10):
    """Find the closest normal images in flattened cell feature space."""
    if not 1 <= k <= len(train):
        raise ValueError("Need at least k normal reference photos")
    x = torch.from_numpy(train).float().flatten(1)
    y = torch.from_numpy(query).float().flatten(1)
    return torch.cdist(y, x).topk(k, largest=False).indices.numpy()


def distances(train, query, k=10):
    """Retrieve similar photos first, then match each cell at the same position."""
    ids = neighbors(train, query, k)
    d = np.stack(
        [np.linalg.norm(train[i] - q, axis=-1) for i, q in zip(ids, query, strict=True)]
    )
    return d[:, 0], d.min(1)


POLICIES = (
    "gap",
    "always",
    "prediction_max",
    "prediction_4sd",
    "nearest_max",
    "nearest_4sd",
    "local_max",
    "local_4sd",
    "rms_max",
    "rms_4sd",
)


def compare(mask, prediction_error, nearest, local, m):
    """Calibration examples precede queries in each distance array."""
    if (
        m < 1
        or len(mask) + m != len(prediction_error)
        or len(local) != len(prediction_error)
        or nearest.shape != local.shape
    ):
        raise ValueError("Expected validation and test distances in the same order")
    small = trim(mask, local[m:].reshape(-1, 32, 32), 0.15)
    out = [mask, small]
    for x in (
        prediction_error,
        nearest.mean(1),
        local.mean(1),
        np.sqrt((nearest**2).mean(1)),
    ):
        for limit in (x[:m].max(), x[:m].mean() + 4 * x[:m].std()):
            out.append(np.where((x[m:] <= limit)[:, None, None], small, mask))
    return np.stack(out, 1)
