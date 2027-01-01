"""Estimate local neural response variation from intact photographs."""

import cv2 as cv
import numpy as np

from normal_parts.data import read
from texture_relation import neighborhoods, scores


def fields(image, fits):
    grid = neighborhoods(image)
    return {
        seed: cv.GaussianBlur(scores(grid, model)["both"], (0, 0), 2 / 3)
        for seed, model in fits.items()
    }


def reference(values):
    if len(values) < 2:
        raise ValueError("Too few normal responses")
    # The outer ring radius spans nine grid steps.
    kernel = np.ones((19, 19), "B")
    peaks = np.stack([cv.dilate(v, kernel) for v in values])
    return peaks.mean(0), peaks.std(0), peaks.max(0)


def fit(root, fits):
    paths = sorted((root / "train/good").glob("*.png"))
    rng = np.random.default_rng(99)
    normal = {s: [] for s in fits}
    for i in rng.permutation(len(paths))[:64]:
        for s, field in fields(read(paths[i]), fits).items():
            normal[s].append(field)
    return {s: reference(rows) for s, rows in normal.items()}


def adjust(field, stats):
    mean, spread, high = stats
    return {
        "both": field,
        "residual": field - high,
        "standard": (field - mean) / (1 + spread),
    }


def candidates(image, state):
    fits, models = state
    for s, field in fields(image, fits).items():
        for name, value in adjust(field, models[s]).items():
            y, x = np.nonzero(value == cv.dilate(value, np.ones((9, 9), "B")))
            ids = np.argsort(-value[y, x], kind="stable")[:8]
            yield (
                f"{name}_{s}",
                [
                    (int(3 * i + 1), int(3 * j + 1), float(value[i, j]))
                    for i, j in zip(y[ids], x[ids], strict=True)
                ],
            )
