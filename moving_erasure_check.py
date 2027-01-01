"""Refit the center and erasure networks on healthy photos."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_erasure import Review
from moving_inspector import collect
from normal_parts.data import load_normals, read
from normal_parts.patch_search import PatchSearch
from normal_parts.warning_cache import score


def check(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    search = PatchSearch.learn(train)
    if search is None:
        return None
    points, bank = collect(train, search)
    paths = sorted((root / "test").glob("*/*.png"))
    result = {}
    for seed in (42, 7):
        model = Review(train, valid, search, points, bank, seed)
        rows = {}
        for p in paths:
            im = read(p)
            masks = model.predict(im)
            group = p.parent.name
            truth = (
                load_mask(root, group, p, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            rows[group + "/" + p.stem] = {
                key: score(mask, truth) for key, mask in masks.items()
            }
        result[str(seed)] = [
            float(model.spare),
            float(model.limit),
            float(model.weak),
            rows,
        ]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
