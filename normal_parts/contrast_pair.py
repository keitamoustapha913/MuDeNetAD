"""Measure pixel agreement across independent normal-only texture fits."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .contrast_insert import ContrastInsert
from .data import load_normals
from .fine_surface_check import evaluate_detector


class Agreement:
    def __init__(self, models):
        self.models = models
        self.limits = [m.limits for m in models]

    def masks(self, image):
        left, right = (m.masks(image) for m in self.models)
        out = {}
        for key in ("3_0", "7_0", "11_0"):
            if key not in left or key not in right:
                continue
            common = left[key] & right[key]
            if common.any():
                out[key] = common
                out[key + "_union"] = left[key] | right[key]
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seeds = [int(s) for s in sys.argv[1:3]]
    if seeds[0] == seeds[1]:
        raise ValueError("Expected distinct training starts")
    root = Path(sys.argv[3])
    train, val = (
        load_normals(root / group / "good") for group in ("train", "validation")
    )
    model = Agreement([ContrastInsert.learn(train, val, seed) for seed in seeds])
    record = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[4]), "xt") as stream:
        json.dump(record, stream, allow_nan=False)
