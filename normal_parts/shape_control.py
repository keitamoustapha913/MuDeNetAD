"""Measure sensitivity to a displaced view and to simulated interior material."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .shape_alarm import InteriorContrast, RingSearch, align, fit, patches


def controls(root):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    search = RingSearch.learn(train)
    template, tiles = fit(patches(train, [search.locate(im) for im in train]))
    held, _ = align(patches(val, [search.locate(im) for im in val]), template)
    model = InteriorContrast.learn(template, tiles, held)
    good = load_normals(root / "test/good")
    tests, _ = align(patches(good, [search.locate(im) for im in good]), template)
    print("tiles", len(tests), "normal contrast limit", model.limit)
    for dx in (0, 1, 2, 3):
        changed = np.roll(tests, dx, axis=2)
        print("shift", dx, sum(model.estimate(tile) is not None for tile in changed))
    for delta in (30, 60, 90, 120):
        changed = tests.copy()
        upper = model.core & (np.indices(template.shape)[0] < template.shape[0] // 2)
        changed[:, upper] = np.clip(changed[:, upper].astype(float) + delta, 0, 255)
        print(
            "insert", delta, sum(model.estimate(tile) is not None for tile in changed)
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    controls(Path(sys.argv[1]))
