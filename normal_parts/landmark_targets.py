"""Refine noisy region targets when recurring texture gives more stable poses."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist

from .atlas import detail


def correspondence(points):
    """Align unordered detections to a common set of spatial slots."""
    centers = points[0]
    for _ in range(5):
        ordered = np.stack(
            [p[linear_sum_assignment(cdist(centers, p))[1]] for p in points]
        )
        centers = ordered.mean(0)
    return ordered


def centroid(field, point, radius):
    x, y = np.round(point).astype(int)
    yy, xx = np.mgrid[
        max(0, y - radius) : min(y + radius, len(field)),
        max(0, x - radius) : min(x + radius, field.shape[1]),
    ]
    weight = field[yy, xx] * ((yy - y) ** 2 + (xx - x) ** 2 < radius**2)
    if weight.sum() < 1:
        return None
    return np.array([np.average(z, weights=weight) for z in (xx, yy)])


def spread(points):
    return np.percentile(np.linalg.norm(points - points.mean(0), axis=-1), 95, axis=0)


def refine_targets(normal, rows, k, shape):
    """Use only the training images, retaining the original confidence filter."""
    keep = rows[:, k - 1, 2] > np.maximum(
        np.quantile(rows[:, k, 2], 0.9), rows[:, k, 2]
    )
    if keep.sum() < 8:
        return rows
    matched = correspondence(rows[keep, :k, :2])
    centers = matched.mean(0)
    separation = pdist(centers).min()
    before = spread(matched)
    if 2 * before.max() >= separation:
        return rows
    scale = np.array(normal[0].shape[1::-1]) / np.array(shape[::-1])
    radius = np.median(rows[keep, :k, 2])
    width = round(min(0.45 * separation, 1.4 * radius) * scale.mean())
    poses = []
    for i in np.flatnonzero(keep):
        energy = detail(normal[i]) ** 2
        updated = (centers + 0.5) * scale
        for _ in range(3):
            new = [centroid(energy, p, width) for p in updated]
            if any(pt is None for pt in new):
                return rows
            updated = np.stack(new)
        poses.append(updated / scale - 0.5)
    poses = np.stack(poses)
    after = spread(poses)
    # A stationary background or a single collapsed slot can look very stable.
    if (after < 1).any() or (after >= 0.8 * before).any():
        return rows
    if np.any(np.linalg.norm(poses.mean(0) - centers, axis=1) > radius):
        return rows
    if min(pdist(p).min() for p in poses) < separation / 2:
        return rows
    refined = rows.copy()
    refined[keep, :k, :2] = poses
    return refined
