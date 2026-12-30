"""Preserve distinct component identities when ranking reflected observations."""

from itertools import permutations

import numpy as np

from . import site_profile_inventory as inventory
from .site_profile_views import FLIPS, restore


def match(records, shape):
    """Match all three anchors together, then restore transverse strip orientation."""
    grids = np.stack(
        [
            restore(record[2][:3], shape, code)
            for record, code in zip(records, FLIPS, strict=True)
        ]
    )
    centers = grids[:, :, 24, 5]
    orders = np.array(list(permutations(range(3))))
    cost = np.linalg.norm(centers[:, orders] - centers[0], axis=-1).sum(-1)
    order = orders[cost.argmin(1)]
    index = np.arange(len(records))[:, None], order
    grids = grids[index]
    for i, code in enumerate(FLIPS):
        if code in (0, 1):
            # One reflection reverses handedness. Without this, opposite
            # strip edges collapse onto the centerline when taking the median.
            grids[i] = grids[i, :, ::-1].copy()
    ends = np.stack([record[1][:3] for record in records])[index]
    return grids, ends


def repeated(records, shape, expected, scale, patterns):
    """Localize the repeated type only when all three profiles are distinct."""
    grids, ends = match(records, shape)
    votes = (abs(ends[..., None] - expected) <= np.ptp(expected) / 6).sum(0)
    if np.any(votes.max(1) <= len(records) // 2):
        return None
    kinds = votes.argmax(1)
    if len(np.unique(kinds)) != 2:
        return None
    grid = np.median(grids, axis=0)
    lengths = np.median(ends, axis=0).astype(int)
    distances = inventory.distances((None, lengths, grid))
    if distances[np.triu_indices(3, 1)].min() < scale:
        return None
    duplicate = np.bincount(kinds).argmax()
    members = []
    for k in np.flatnonzero(kinds == duplicate):
        consistent = abs(ends[:, k] - expected[duplicate]) <= np.ptp(expected) / 6
        outlines = [
            inventory.project(shape, g, patterns[duplicate], scale)
            for g in grids[consistent, k]
        ]
        members.append(np.mean(outlines, axis=0) >= 0.5)
    return members


def reconcile(mask, members):
    """Preserve the earlier outline if it already covers most of each copy."""
    if members is None or any(not member.any() for member in members):
        return mask
    if all(mask[member].mean() >= 0.5 for member in members):
        return mask
    return np.logical_or.reduce(members)


def propose(scans, index, shape, expected, detector):
    """Reuse the original four observations before selecting individual endpoints."""
    return repeated(scans[index][1], shape, expected, detector[3], detector[4])
