"""Recover empty predictions with image-level support from two other fits."""

import numpy as np


def source(primary, repeat, candidate, other):
    """Choose one mask from four pixel areas, without looking at annotations."""
    if primary:
        return 0
    if repeat and (candidate or other):
        return 1
    if candidate and other:
        return 2 if candidate <= other else 3
    return 0


def select(primary, repeat, candidate, other):
    """Preserve the primary mask and invoke other predictors lazily on silence.

    Each additional predictor is a zero-argument callable returning a boolean
    mask on the same grid. Agreement concerns presence, not spatial overlap.
    """
    if primary.ndim != 2 or primary.dtype != np.bool_:
        raise ValueError("Expected a binary mask")
    if primary.any():
        return primary
    masks = (primary, repeat(), candidate(), other())
    if any(m.shape != primary.shape or m.dtype != np.bool_ for m in masks):
        raise ValueError("All masks must share a binary grid")
    return masks[source(*(np.count_nonzero(m) for m in masks))]
