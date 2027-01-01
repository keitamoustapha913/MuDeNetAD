"""Refit the chosen review through the common inspector and verify pixel counts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_live import Inspector
from .shared_origin_report import read as archive
from .shared_origin_report import replay
from .warning_cache import score


def verify(root, seed, expected, *, blend_material=False):
    inspector = Inspector.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        blend_material=blend_material,
    )
    if inspector.route != "mixture":
        raise ValueError("Unexpected representation")
    pending = expected.copy()
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        mask = inspector.predict(image)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        if score(mask, truth) != pending.pop(group + "/" + path.stem):
            raise ValueError(path)
    if pending:
        raise ValueError("Missing photos")
    return len(expected)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = {p.name: p for p in map(Path, sys.argv[2:])}
    base, cases = archive(seed)
    revised = replay(base, cases, "hue", "first")
    for p, r in cases.items():
        if r is not None:
            print(p, seed, verify(roots[p], seed, revised[p]))
