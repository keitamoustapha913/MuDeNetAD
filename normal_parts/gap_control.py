"""Measure border trimming on triangular cuts in held-out good photos."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .gap_practice import fit, masks
from .gap_support import supported
from .local_depth import depth
from .outline_distance import gray
from .warning_cache import score


def cut(image, outline, rng):
    plane = gray(image)
    field = outline.estimate(image)
    points = np.argwhere(abs(field) < 0.5)
    y, x = points[rng.integers(len(points))]
    angle = rng.uniform(0, 2 * np.pi) + np.arange(3) * 2 * np.pi / 3
    scale = rng.uniform(0.03, 0.12) * min(plane.shape)
    vertices = [x, y] + scale * np.stack((np.cos(angle), np.sin(angle)), 1)
    shape = (
        cv.fillConvexPoly(np.zeros_like(plane), np.rint(vertices).astype("i"), 1) > 0
    )
    edited = image.copy()
    edited[shape] = 0
    return edited, shape & (plane > outline.threshold)


def run(root, seed):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    fitted = fit(train, val[::2], seed)
    model = fitted[0]
    rng = np.random.default_rng(108)
    trials = []
    for im in val[1::2]:
        for _ in range(4):
            edited, truth = cut(im, model.outline, rng)
            gaps = model.masks(edited)
            old = gaps["grow9"]
            outputs = masks(fitted, edited, old)
            seeds = gaps["joint"] & (depth(model.outline, edited) > 1)
            fixed = supported(old, seeds, (12,)).get("12", old)
            trials.append(
                {
                    name: score(part, truth)
                    for name, part in {
                        "original": old,
                        "fixed": fixed,
                        **{name: outputs.get(name + "_12", old) for name in fitted[2]},
                    }.items()
                }
            )
    return trials


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), seed)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
