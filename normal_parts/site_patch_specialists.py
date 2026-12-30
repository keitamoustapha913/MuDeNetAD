"""Test whether color edits and moved patches need separate transfer classifiers."""

import numpy as np
import torch

from . import site_patch_ranges as pr
from . import site_transfer_residual as tr


def subset(groups, mode):
    out = []
    for x, y in groups:
        if len(x) != 192 or len(y) != 192:
            raise ValueError(
                "Expected 48 clean crops followed by 144 interleaved edits"
            )
        i = torch.arange(len(x))
        ids = (i < 48) | ((i - 48) % 3 == 0)
        if mode == "colors":
            out.append((x[ids], y[ids]))
        elif mode == "moves":
            out.append((x[(i < 48) | ~ids], y[(i < 48) | ~ids]))
        else:
            raise ValueError("Expected colors or moves")
    return out


def grow(scores, n, seeds):
    median = np.median(scores[:n], axis=0)
    return tr.expand(scores[n:] - np.maximum(0, median), seeds)


def variants(x, full, color, moved, n):
    combined = (color + moved) * 0.5
    initial = pr.alarm_seeds(x, full, n)
    tint = pr.alarm_seeds(x, color, n)
    shift = pr.alarm_seeds(x, moved, n)
    mean = pr.alarm_seeds(x, combined, n)
    a = grow(color, n, tint)
    b = grow(moved, n, shift)
    majority = (initial & tint) | (initial & shift) | (tint & shift)
    return np.stack(
        [
            tr.expand(full[n:], initial),
            grow(full, n, initial),
            a,
            b,
            a | b,
            grow(combined, n, mean),
            grow(full, n, initial | shift | tint),
            grow(full, n, majority),
        ],
        1,
    )


def compare(sources, x, n, seed):
    full = pr.neural(sources, x, seed, slice(None))
    color = pr.neural(subset(sources, "colors"), x, seed, slice(None))
    moved = pr.neural(subset(sources, "moves"), x, seed, slice(None))
    return variants(x, full, color, moved, n)
