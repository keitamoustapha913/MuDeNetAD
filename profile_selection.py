"""Choose the number of spatial regions from agreement of normal-image fits."""

import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist

from spatial_profiles import regions


def agreement(a, b):
    """Adjusted Rand index for label maps, independent of cluster ordering."""
    if a.shape != b.shape or a.size < 2:
        raise ValueError("Need matching partitions of at least two cells")
    _, x = np.unique(a.ravel(), return_inverse=True)
    _, y = np.unique(b.ravel(), return_inverse=True)
    cols = int(y.max() + 1)
    table = np.bincount(x * cols + y, minlength=(x.max() + 1) * cols).reshape(-1, cols)

    def pairs(n):
        return np.sum(n * (n - 1)) / 2

    r, c = pairs(table.sum(0)), pairs(table.sum(1))
    expected = r * c / pairs(table.sum())
    denominator = (r + c) / 2 - expected
    return float((pairs(table) - expected) / denominator) if denominator else 1.0


def separation(distances, labels):
    """Mean silhouette of sites using distances within the joint response space."""
    _, group, sizes = np.unique(labels.ravel(), return_inverse=True, return_counts=True)
    if len(sizes) < 2:
        return 0.0
    means = np.stack(
        [distances[:, group == i].mean(1) for i in range(len(sizes))], axis=1
    )
    n = sizes[group]
    ids = np.arange(len(group))
    own = means[ids, group] * n / np.maximum(n - 1, 1)
    means[ids, group] = np.inf
    other = means.min(1)
    return float(
        np.mean(
            np.where(
                n > 1, (other - own) / np.maximum(np.maximum(other, own), 1e-10), 0
            )
        )
    )


def select(first, second, counts=range(2, 9)):
    normalized = [
        (x - x.mean((0, 1))) / x.std((0, 1)).clip(0.01) for x in (first, second)
    ]
    average = np.mean(normalized, 0)
    z = cv.GaussianBlur(average, (5, 5), 1).reshape(-1, average.shape[-1])
    blurred = cdist(z, z)
    raw = average.reshape(-1, average.shape[-1])
    distances = cdist(raw, raw)
    scores = {}
    maps = {}
    for k in counts:
        a, b = regions(first, k), regions(second, k)
        maps[k] = regions(average, k)
        scores[k] = {
            "agreement": agreement(a, b),
            "separation": separation(distances, maps[k]),
            "smoothed": separation(blurred, maps[k]),
        }
    return maps, scores
