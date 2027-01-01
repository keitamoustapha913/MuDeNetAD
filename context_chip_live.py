"""Fit the complete inspector and record the selected review for each test photo."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells_check import annotations
from context_chip_review import ChipInspector
from normal_parts.data import read
from normal_parts.warning_cache import score


def boundaries(mask):
    result = [mask]
    for width in (3, 5):
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
        for op in (cv.erode, cv.dilate):
            result.append(op(mask.astype("uint8"), kernel) > 0)
    return result


def check(root, seed, confirmation):
    train, valid = [
        np.stack([read(p, 320) for p in sorted((root / group / "good").glob("*.png"))])
        for group in ("train", "validation")
    ]
    model = ChipInspector.fit(train, valid, seed, confirmation)
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    predictions = {}
    for path in paths:
        route, mask = model.inspect(read(path, 320), shape)
        variants = boundaries(mask)
        truth = annotations(root, [path])[0]
        predictions[path.parent.name + "/" + path.stem] = [
            route,
            [score(m, truth) for m in variants],
        ]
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
