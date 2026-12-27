"""Refit a shared normal patch classifier and measure all proposals."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .scale_coherence import VerifiedCoherence

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    runs = [((42, 7), "full"), ((13, 31), "full")]
    if "--control" in sys.argv:
        runs.append(((42, 7), "position"))
    if "--repeat" in sys.argv:
        runs = runs[1:2]
    for arg in (a for a in sys.argv[2:] if a not in ("--control", "--repeat")):
        root = Path(arg)
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for seeds, mode in runs:
            model = VerifiedCoherence.learn(train, val, seeds, mode)
            rec = evaluate_detector(root, model)
            print(root.name, seeds, mode, model.limits, flush=True)
            with lzma.open(folder / f"{root.name}_{seeds[0]}_{mode}.xz", "wt") as f:
                json.dump(rec, f, allow_nan=False)
        del train, val
