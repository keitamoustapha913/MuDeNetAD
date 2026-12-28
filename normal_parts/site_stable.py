"""Generate repeatable center supervision from unordered sets of healthy parts."""

import numpy as np

from .peak_set import derivatives, scan


def edges(image):
    dx, dy = derivatives(image)
    # Sobel on an 8-bit image gives integral components. Compare squared lengths
    # before normalization to avoid splitting ties at the selection boundary.
    squared = dx.astype(np.int32) ** 2 + dy.astype(np.int32) ** 2
    y, x = np.where(squared > max(144, np.percentile(squared, 85)))
    norm = np.sqrt(squared[y, x].astype(np.float64))
    return dx.shape, x, y, dx[y, x] / norm, dy[y, x] / norm


def canonical(points):
    """Make the random crop index independent of the order of detections."""
    order = np.lexsort((points[:, :, 0], points[:, :, 1]))
    return np.take_along_axis(points, order[:, :, None], axis=1)


def targets(images, pop):
    return canonical(
        np.stack([scan(edges(im), pop.radius, pop.count)[:, 1:] for im in images])
    )
