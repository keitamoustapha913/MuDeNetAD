"""Fit the complete inspector and record the selected review for each test photo."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells_check import annotations
from context_complete_cells import CompleteCells
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, seed, confirmation):
    train, valid = [
        np.stack([read(p, 320) for p in sorted((root / group / "good").glob("*.png"))])
        for group in ("train", "validation")
    ]
    model = CompleteCells(train, valid, seed, confirmation)
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    predictions = {}
    for path in paths:
        route, mask = model.inspect(read(path, 320), shape)
        truth = annotations(root, [path])[0]
        predictions[path.parent.name + "/" + path.stem] = [route, score(mask, truth)]
    return [root.name, seed, confirmation, predictions]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])),
            allow_nan=False,
        )
    )
