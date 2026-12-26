"""Evaluate neural segmentation of components learned from normal images."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .island_segment import IslandSegment

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    model = IslandSegment.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = evaluate_detector(root, model)
    print(model.limits, flush=True)
    (Path(sys.argv[3]) / f"{root.name}-{seed}.json.xz").write_bytes(
        lzma.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode())
    )
