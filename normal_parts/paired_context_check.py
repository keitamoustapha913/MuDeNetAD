"""Refit the full paired reflection decision on all test images."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .highlight_context import PairedContext

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    for arg in sys.argv[2:]:
        root = Path(arg)
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for offset in (0, 1000):
            model = PairedContext(
                train, val, tuple(offset + s for s in (42, 7, 13, 31))
            )
            rec = evaluate_detector(root, model)
            print(
                root.name,
                offset,
                [k for k, (t, v) in rec["images"].items() if v],
                flush=True,
            )
            with lzma.open(folder / f"{root.name}_{offset}.xz", "wt") as f:
                json.dump(rec, f, allow_nan=False)
        del train, val
