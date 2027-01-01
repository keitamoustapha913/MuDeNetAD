"""Measure how much a surface patch departs from its surrounding color distribution."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import load_normals
from normal_parts.site_exposure import discover, downsample, fit
from normal_parts.site_interior import crops
from texture_candidates_check import evaluate
from tile_reliability_check import empty


def distance(image, radius):
    x = image.astype(float)

    def ring(a):
        outer = 4 * radius + 1
        inner = 2 * radius + 1

        def total(k):
            return cv.boxFilter(a, -1, (k, k), normalize=False)

        return (total(outer) - total(inner)) / (outer**2 - inner**2)

    mean = ring(x)
    moment = np.stack([ring(x * x[..., i : i + 1]) for i in range(3)], axis=-1)
    covariance = moment - mean[..., None] * mean[..., None, :] + 9 * np.eye(3)
    delta = cv.blur(x, (radius, radius)) - mean
    whitened = np.linalg.solve(covariance, delta[..., None])[..., 0]
    return np.sqrt((delta * whitened).sum(-1).clip(0)).astype("f")


def candidates(image, support):
    parts = list(crops(image, support))
    for radius in (3, 7, 11):
        points = []
        for center, crop in parts:
            score = distance(crop, radius)
            y, x = np.indices(score.shape)
            score[np.hypot(y - 47.5, x - 47.5) > 48 - 2 * radius] = 0
            maxima = (score == cv.dilate(score, np.ones((13, 13), "B"))) & (score > 0)
            for i, j in zip(*np.nonzero(maxima), strict=True):
                px, py = np.rint(
                    center + (np.array([j, i]) - 47.5) * support.scale / 48 - 0.5
                ).astype(int)
                points.append((int(py), int(px), float(score[i, j])))
        yield str(radius), sorted(points, key=lambda t: -t[2])[:8] or [(0, 0, 0.0)]


def inspect(root, seed):
    data = load_normals(root / "train/good")
    support = discover(fit(downsample(data), seed), data)
    if support is None:
        return [root.name, seed, None]
    return [root.name, seed, evaluate(root, empty(), support, candidates)[1:]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for seed in (42, 7):
            print(json.dumps(inspect(root, seed), allow_nan=False), flush=True)
