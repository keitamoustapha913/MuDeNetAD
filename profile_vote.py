"""Combine local alarms and votes from multiple partitions of normal response maps."""

import cv2 as cv
import numpy as np

from dense_compatibility import Compatibility, calibrated
from dense_regions import strength, thresholds
from spatial_profiles import measure, profiles, regions


def votes(average, train, valid, query):
    """Use every region count, with both whole and interior measurements."""
    ballots = []
    for k in range(2, 9):
        labels = regions(average, k)
        for margin in (0.0, 0.3):
            values = measure(labels, train, valid, query, margin)
            ballots.append(values[:, labels] > 1)
    return np.stack(ballots)


def combine(ballots, local):
    majority = ballots.sum(0) > len(ballots) // 2
    interior = ballots[1::2]
    near = interior.sum(0) >= len(interior) - 1
    active = local.any((1, 2), keepdims=True)
    return {
        "local": local,
        "majority": majority,
        "near": near,
        "majority_first": np.where(
            majority.any((1, 2), keepdims=True), majority, local
        ),
        "local_first": np.where(active, local, majority),
        "local_then_near": np.where(active, local, near),
    }


def predict(train, valid, query, pair):
    maps = []
    alarms = []
    for seed in pair:
        net = Compatibility.fit(train, seed, False)
        p = profiles(net, train)
        maps.append((p - p.mean((0, 1))) / p.std((0, 1)).clip(0.01))
        val = net.maps(valid)
        calibration, _ = calibrated(val, val)
        fields, _ = calibrated(val, net.maps(query))
        floor, limit = thresholds(calibration, 0.99)
        alarms.append(np.stack([strength(field, floor) > limit for field in fields]))
    ballots = votes(np.mean(maps, 0), train, valid, query)
    return combine(ballots, np.any(alarms, axis=0))


def resize(mask, shape):
    return cv.resize(np.float32(mask), shape[::-1]) > 0.5
