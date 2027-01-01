"""Refit the entire updated route and compare per-photo pixel counts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_damage import DamageReview
from moving_damage_report import corrected
from moving_damage_report import read as archive
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def verify(root, seed):
    detector = DamageReview.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    model = detector.model
    expected = corrected(seed, *archive(seed), model.search.count, model.width)[
        root.name
    ]
    count = len(expected)
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        mask = detector.predict(im)
        g = p.parent.name
        truth = (
            load_mask(root, g, p, mask.shape)
            if g != "good"
            else np.zeros(mask.shape, bool)
        )
        if expected.pop(g + "/" + p.stem) != score(mask, truth):
            raise ValueError(p)
    if expected:
        raise ValueError("Missing photos")
    print(seed, model.search.count, model.width, count)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]), int(sys.argv[2]))
