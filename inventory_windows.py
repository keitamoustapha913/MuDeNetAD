"""Measure how much local agreement helps rank type-specific surface marks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from inventory_surface import describe, fit_types, novelty, surface_features
from inventory_surface_check import measure
from localization_metrics import load_mask
from normal_parts import item_detail
from normal_parts.data import load_normals, read


def average(scores, points, width):
    if width < 1 or width % 2 == 0:
        raise ValueError("Expected an odd positive width")
    y, x = (points // 2).T
    grid = np.zeros((len(scores), 48, 48), "f")
    grid[:, y, x] = scores
    return np.stack([cv.blur(im, (width, width))[y, x] for im in grid])


def sweep(train, query, frames, n, nval, ngood, truth):
    x = describe(train, n)
    inner = describe(train, n, 50)
    full = np.concatenate([x, inner], 2)
    q = np.concatenate([describe(query, n, r) for r in [100, 50]], 2)
    ref, points = surface_features(train)
    qry, _ = surface_features(query)
    pooled = novelty(ref, qry, np.zeros(len(train)), np.zeros(len(query)))
    out = {}
    for seed in [42, 7]:
        fitted = fit_types(x, seed, inner)
        if fitted is None:
            return None
        clf = fitted[2]
        typed = novelty(ref, qry, clf(full).ravel() > 0, clf(q).ravel() > 0)
        out[seed] = {
            name: {
                w: measure(average(z, points, w), points, frames, nval, ngood, truth)
                for w in [1, 3, 5, 7, 9]
            }
            for name, z in [
                ("pooled", pooled),
                ("typed", typed),
                ("excess", typed - pooled),
            ]
        }
    return out


def check(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    good = load_normals(root / "test/good")
    paths = sorted((root / "test/structural_anomalies").glob("*.png"))
    images = np.stack([read(p) for p in paths])
    truth = np.stack(
        [load_mask(root, p.parent.name, p, images.shape[1:3]) for p in paths]
    )
    for cell, params in item_detail.discover(train):
        bank, frames = item_detail.crops(train, cell, params)
        query, poses = item_detail.crops(
            np.concatenate([valid, good, images]), cell, params
        )
        if np.isfinite(frames).all() and np.isfinite(poses[: len(valid)]).all():
            yield sweep(bank, query, poses, params[0], len(valid), len(good), truth)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(list(check(Path(sys.argv[1]))), allow_nan=False))
