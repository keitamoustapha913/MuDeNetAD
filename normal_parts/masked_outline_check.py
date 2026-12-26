"""Measure silhouette stability on all routes and evaluate eligible models."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .masked_outline import OutlineInspector, eligible, stability


def run(root, seed):
    train = load_normals(root / "train/good")
    stats = stability(train)
    if not eligible(stats):
        return {"limits": stats}
    model = OutlineInspector.learn(train, load_normals(root / "validation/good"), seed)
    if model is None:
        raise ValueError("No normal shape variation")
    return evaluate_detector(root, model)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    out = Path(sys.argv[1])
    seed = int(sys.argv[2])
    for path in sys.argv[3:]:
        root = Path(path)
        data = run(root, seed)
        print(root.name, seed, data["limits"], flush=True)
        with lzma.open(out / f"{root.name}-{seed}.json.xz", "wt") as stream:
            json.dump(data, stream, separators=(",", ":"), allow_nan=False)
