"""Estimate a displaced extension by matching rotated normal support to local ridges."""

import numpy as np
import torch

from context_bend import bend, ridge
from context_cells import restore


def shapes(region, rows):
    mask, _, cols = region
    straight = torch.from_numpy(mask[rows, cols]).float()
    width = straight.shape[1]
    angles = torch.linspace(-1.3, 1.3, 53)
    cuts = torch.arange(width // 2 + 1)
    angle, pivot = torch.cartesian_prod(angles, cuts.float()).T
    changed = bend(straight.expand(len(angle), -1, -1), angle, pivot)
    return straight, changed


def match(test, region, rows):
    straight, changed = shapes(region, rows)
    area = changed.sum((1, 2)).clamp_min(1)
    evidence = ridge(test).flatten(1) @ changed.flatten(1).T / area.sqrt()
    choice = evidence.argmax(1)
    displaced = changed[choice] > 0.4
    return displaced, (displaced | (straight > 0))


def predict(test, sites, flags, region, rows, shape):
    out = [{}, {}]
    ids = np.flatnonzero(flags)
    if not len(ids):
        return out
    mask, _, cols = region
    for results, tiles in zip(out, match(test[ids], region, rows), strict=True):
        for i, tile in zip(ids, tiles, strict=True):
            frame, cell, matrix = sites[i]
            proposal = np.zeros_like(mask)
            proposal[rows, cols] = tile.numpy()
            results.setdefault(frame, np.zeros(shape, bool))
            results[frame] |= restore(shape, cell, matrix, proposal)
    return out
