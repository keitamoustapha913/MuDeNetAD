"""Measure region coverage and alternative closing masks on material predictions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .adaptive_origin import AdaptiveOrigin
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .region_repair import Extent

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    model, _ = AdaptiveOrigin.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = evaluate_detector(root, Extent(model))
    with lzma.open(sys.argv[3], "wt") as stream:
        json.dump(data, stream, allow_nan=False)
