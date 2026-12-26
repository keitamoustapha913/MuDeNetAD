"""Evaluate background intrusion predictions calibrated on normal photographs."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .background_intrusion import Intrusion
from .data import load_normals
from .fine_surface_check import evaluate_detector

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    model = Intrusion.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        compact="--compact" in sys.argv,
    )
    data = evaluate_detector(root, model)
    with lzma.open(sys.argv[3], "wt") as stream:
        json.dump(data, stream, allow_nan=False)
