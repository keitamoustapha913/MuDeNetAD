"""Fit normal references and evaluate alternative object novelty thresholds."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .overhang import Overhang

if __name__ == "__main__":
    cv.setNumThreads(1)
    root = Path(sys.argv[1])
    model = Overhang.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    if model is None:
        raise ValueError("No reference objects")
    data = evaluate_detector(root, model)
    with lzma.open(sys.argv[2], "wt") as stream:
        json.dump(data, stream, allow_nan=False)
