"""Refit landmarks and record patch memory evidence."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .interior_memory import InteriorMemory

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    model = InteriorMemory.learn(
        train,
        val,
        detector,
        detector.radius * max(train.shape[1:3]) / 96,
        seed,
        robust="--robust" in sys.argv,
        restrict="--support" in sys.argv,
        frequency=0.05 if "--common" in sys.argv else 0.0,
    )
    print(seed, model.limits, flush=True)
    data = evaluate_detector(root, model)
    with lzma.open(sys.argv[3], "wt") as stream:
        json.dump(data, stream, allow_nan=False)
