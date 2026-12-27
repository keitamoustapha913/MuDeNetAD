"""Refit the detector before evaluating the pixel predictor."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .hollow_extent import ExtentCheck

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    model = ExtentCheck(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        tuple(map(int, sys.argv[3:])) or (42, 7, 13, 31),
    )
    record = evaluate_detector(root, model)
    print([(k, v) for k, (t, v) in record["images"].items() if v])
    with lzma.open(Path(sys.argv[2]), "wt") as f:
        json.dump(record, f, allow_nan=False)
