"""Refit normal context links and measure independent local appearance errors."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .paired_novelty import PairedNovelty
from .shared_composition import SharedComposition

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = SharedComposition.learn(train, val, seed)
    if model.route != "context":
        raise ValueError(model.route)
    probe = PairedNovelty.learn(model, train, val)
    print(root.name, probe.limits, flush=True)
    result = evaluate_detector(root, probe)
    with lzma.open(Path(sys.argv[3]) / f"{root.name}-{seed}.json.xz", "wt") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
