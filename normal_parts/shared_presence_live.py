"""Refit the selected presence model and verify its single-image pixel counts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_presence import Mixture
from .shared_presence_report import dataset, replay
from .warning_cache import score


def verify(root, seed, expected):
    model = Mixture.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model is None:
        raise ValueError("Expected stable regions")
    remaining = expected.copy()
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        mask = model.predict(image)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        if score(mask, truth) != remaining.pop(group + "/" + path.stem):
            raise ValueError(path)
    if remaining:
        raise ValueError("Missing photos")
    return len(expected)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = {p.name: p for p in map(Path, sys.argv[2:])}
    seed = int(sys.argv[1])
    base, cases = dataset(seed)
    selected = replay(base, cases, "present")
    for p, r in cases.items():
        if r is not None:
            print(p, seed, verify(roots[p], seed, selected[p]))
