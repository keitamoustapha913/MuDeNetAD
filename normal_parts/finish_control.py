"""Measure compact-part selection under controlled appearance changes."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .compact_finish import CompactFinish
from .data import load_normals


def exercise(model, images, seed):
    rng = np.random.default_rng(seed)
    tasks = {
        "intact": (0, 0, 0),
        "light": (25, 25, 25),
        "cool": (18, 0, -18),
        "warm": (-18, 0, 18),
        "mild": (-8, 0, 8),
    }
    rows = []
    for image in images:
        centers = model.search.locate(image)[:-1, :2]
        parts = []
        for point in centers:
            region = np.zeros(image.shape[:2], np.uint8)
            cv.circle(region, tuple(np.rint(point).astype(int)), model.radius, 1, -1)
            parts.append(region > 0)
        if len(parts) < 2:
            raise ValueError("Need at least two candidates")
        prior = np.logical_or.reduce(parts)
        chosen = parts[rng.integers(len(parts))]
        row = {}
        for name, offset in tasks.items():
            copy = image.copy()
            copy[chosen] = np.uint8(np.clip(copy[chosen].astype(int) + offset, 0, 255))
            masks = model.masks(copy, prior)
            row[name] = {
                mode: bool(np.array_equal(mask, chosen)) for mode, mask in masks.items()
            }
        rows.append(row)
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    root = Path(sys.argv[1])
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    reports = {}
    for fold in (0, 1):
        model = CompactFinish.learn(train, val[fold::2])
        reports[str(fold)] = exercise(model, val[1 - fold :: 2], 42 + fold)
    print(json.dumps(reports, allow_nan=False))
