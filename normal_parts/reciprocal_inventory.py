"""Find surplus regions from the count and positions of healthy segmentations."""

import cv2 as cv
import numpy as np


def objects(active, limit):
    _, labels, stats, centers = cv.connectedComponentsWithStats(active.astype("uint8"))
    ids = 1 + np.flatnonzero(stats[1:, cv.CC_STAT_AREA] > limit)
    ids = ids[np.argsort(centers[ids, 0])]
    return labels, ids, centers[ids, 0] / active.shape[1], stats[ids, cv.CC_STAT_AREA]


def ranges(observations):
    """Require a stable count and non-overlapping healthy position ranges."""
    if len(observations) < 2 or len({len(x) for x in observations}) != 1:
        return None
    if not len(observations[0]):
        return None
    low, high = np.min(observations, axis=0), np.max(observations, axis=0)
    if np.any(high[:-1] >= low[1:]):
        return None
    return low, high


def surplus(active, limit, intervals):
    labels, ids, positions, areas = objects(active, limit)
    low, high = intervals
    extra = len(ids) - len(low)
    if extra <= 0:
        return {}
    # Control assumes the smallest objects are surplus, irrespective of placement.
    result = {"size": np.isin(labels, ids[areas.argsort()[:extra]])}
    fits = (positions[:, None] >= low) & (positions[:, None] <= high)
    if (fits.sum(0) == 1).all():
        result["position"] = np.isin(labels, ids[~fits.any(1)])
    return result


def compare(val, test, axis, limits, predict):
    observed = {name: [] for name in limits}
    for raw in val:
        for name, active in predict(raw).items():
            observed[name].append(objects(active, limits[name])[2])
    bounds = {name: ranges(rows) for name, rows in observed.items()}
    enabled = {name: b for name, b in bounds.items() if b is not None}
    if not enabled:
        return {}
    changes = {
        method + "_" + name: {} for name in enabled for method in ("size", "position")
    }
    for i, raw in enumerate(test):
        for name, active in predict(raw).items():
            if name in enabled:
                for method, mask in surplus(
                    active, limits[name], enabled[name]
                ).items():
                    changes[method + "_" + name][i] = mask.T if axis else mask
    return changes
