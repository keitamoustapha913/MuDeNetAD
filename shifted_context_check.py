"""Calibrate translated patch distances at dense neural peaks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from normal_parts.data import load_normals, read
from shifted_context import ShiftedReview


def check(root, keys):
    model = ShiftedReview(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    rows = {}
    for key in keys:
        im = read(root / "test" / (key + ".png"))
        mask, d = model.candidate(im)
        rows[key] = [int(mask.sum()), d]
    return {"valid": model.calibration, "rows": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = [
        line.split() for line in Path("five_fresh_42.txt").read_text().splitlines()[1:]
    ]
    for root in map(Path, sys.argv[1:]):
        keys = [
            key
            for product, key, _, _, area in records
            if product == root.name and int(area) == 0
        ]
        print(json.dumps([root.name, check(root, keys)], allow_nan=False), flush=True)
