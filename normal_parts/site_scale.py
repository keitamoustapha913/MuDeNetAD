"""Estimate location-specific normal variation before learning patch compatibility."""

import numpy as np
from scipy.ndimage import uniform_filter


def standardize(normal, query):
    """Shrink local variance toward typical variance of each feature."""
    if len(normal) < 2 or normal.shape[1:] != query.shape[1:]:
        raise ValueError("Expected matching patch features and multiple controls")
    var = normal.var(0)
    scale = np.sqrt(0.9 * var + 0.1 * var.mean(0)).clip(1e-4)
    return (query - normal.mean(0)) / scale


def scans(values):
    """Look for contiguous evidence at several scales in a square grid."""
    side = int(np.sqrt(values.shape[1]))
    grid = values.reshape(len(values), side, side)
    return np.stack(
        [
            uniform_filter(grid, size=(1, k, k), mode="constant")[
                :, k // 2 : side - (k - 1) // 2, k // 2 : side - (k - 1) // 2
            ].max((1, 2))
            for k in (1, 3, 5)
        ],
        1,
    )
