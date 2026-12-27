"""Refit normal-only hollow detectors and independently count proposed pixels."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .local_hollow import Hollow

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    controls = "--controls" in sys.argv
    runs = (
        [((42, 7), True), ((13, 31), True), ((42, 7), False)]
        if controls
        else [((42, 7, 13, 31), True)]
    )
    for name in (arg for arg in sys.argv[2:] if arg != "--controls"):
        root = Path(name)
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for seeds, align in runs:
            model = Hollow.learn(train, val, seeds, align)
            rec = evaluate_detector(root, model)
            print(root, seeds, align, model.limits, flush=True)
            filename = (
                f"{root.name}_{seeds[0]}_{align}.xz" if controls else root.name + ".xz"
            )
            with lzma.open(folder / filename, "wt") as f:
                json.dump(rec, f, allow_nan=False)
        del train, val
