"""Estimate displacement of a learned material boundary from patch posteriors."""

import numpy as np

from .site_material_boundary import splits
from .site_material_interleaving import classify

POLICIES = ("support", "median", "healthy range")


def refine(predictions, native, grid, pairs, areas):
    valid, test, train = predictions
    normal = np.concatenate((train, valid))
    updates = [[None, None] for _ in areas]
    for pair in pairs:
        centers = np.array([np.argwhere(grid[i]).mean(0) for i in pair])
        axis = np.abs(centers[1] - centers[0]).argmax()
        a, b = np.asarray(pair)[centers[:, axis].argsort()]
        cell = grid[[a, b]].any(0).swapaxes(0, axis)
        ref, fit, size = splits(normal.swapaxes(1, axis + 1), cell, a, b)
        if fit.min() <= 0.5 or not size.min():
            continue
        low, high = ref.min(), ref.max()
        cuts, quality, smaller = splits(test.swapaxes(1, axis + 1), cell, a, b)
        # Both materials must survive. Allow one healthy spread of confidence loss.
        eligible = (
            ((cuts < low) | (cuts > high))
            & (smaller >= size.min() / 2)
            & (quality >= fit.min() - np.ptp(fit))
        )
        pos = np.arange(native.shape[axis + 1]) // 8
        pos = pos[:, None] if axis == 0 else pos[None, :]
        for i in np.flatnonzero(eligible):
            cut = cuts[i]
            region = native[a if cut < low else b]
            if areas[i] != region.sum():
                continue
            for j, edge in enumerate((np.median(ref), np.clip(cut, low, high))):
                mask = region & ((pos < cut) != (pos < edge))
                if mask.any():
                    updates[i][j] = mask
    return updates


def inspect(prepared, areas, seed):
    if prepared is None:
        return None
    native, pairs, grid, bank, query, n, _ = prepared
    if not np.isin(areas, native.sum((1, 2))).any():
        return None
    predictions = classify((bank, query[:n], query[n:]), grid, seed, include_train=True)
    if predictions is None:
        return None
    return refine(predictions, native, grid, pairs, areas)
