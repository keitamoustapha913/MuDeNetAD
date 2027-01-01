"""Refit the changed route and verify every mask's size and overlap."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_cell_detail import CellReview
from .shared_cell_detail_report import read as archive
from .shared_cell_detail_report import selected
from .warning_cache import score


def verify(root, seed):
    detector = CellReview.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    expected = selected(seed, archive(seed))[root.name]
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
    print(seed, count)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]), int(sys.argv[2]))
