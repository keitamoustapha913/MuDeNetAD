"""Evaluate attachment errors with normal-only calibration."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .junction import Junction
from .strand import Strand

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    val = load_normals(root / "validation/good")
    train = load_normals(root / "train/good")
    model = Strand.learn(train, val, seed)
    model = Junction.learn(train, val, model, seed, shifted="--shifted" in sys.argv[4:])
    data = evaluate_detector(root, model)
    data["pixels"] = int(val.shape[1] * val.shape[2])
    print(model.limits["window"], flush=True)
    (Path(sys.argv[3]) / f"{root.name}-{seed}.json.xz").write_bytes(
        lzma.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode())
    )
