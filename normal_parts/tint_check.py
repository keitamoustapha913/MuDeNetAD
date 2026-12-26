"""Compare the full variant-sensitive region with local color changes."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, register
from .discovery import appearance_modes
from .fine_surface_check import evaluate_detector
from .imprint import Recheck
from .imprint_check import landmarks
from .tint import Tint

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    points, side = landmarks(train, seed, sys.argv[4:])
    local = Recheck.learn(train, val, points, side, seed, rotate=True)
    labels = appearance_modes(train, seed)
    aligned, template, _ = register(train)
    centers = np.stack(
        [aligned[labels == k].mean(0, dtype="f") for k in np.unique(labels)]
    )
    scales = np.stack(
        [aligned[labels == k].std(0, dtype="f") for k in np.unique(labels)]
    )
    model = Tint.learn(template, centers, scales, local, val)
    print(model.limits, flush=True)
    data = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "wt") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
