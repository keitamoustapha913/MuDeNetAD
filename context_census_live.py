"""Refit the whole review and record the proposals from its live interface."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_census_review import Shortage
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    review = Shortage.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    if review is None:
        return None
    rows = {}
    total = 0
    for path in sorted((root / "test").glob("*/*.png")):
        total += 1
        im = read(path)
        key = path.parent.name + "/" + path.stem
        result = review.propose(im)
        if result is None:
            continue
        mask, override = result
        t = (
            np.zeros(im.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, im.shape[:2])
        )
        rows[key] = [bool(override), score(mask, t)]
    return total, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))
