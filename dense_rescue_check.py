"""Audit all empty baseline predictions, including all normal photographs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_rescue import DenseRescue, region
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count


def diagnostic(field, mask, truth, limit):
    peak = float(field.max())
    rank = None
    inside = None
    if truth.any():
        cells = (
            cv.resize(truth.astype("f"), field.shape[::-1], interpolation=cv.INTER_AREA)
            > 0
        )
        inside = float(field[cells].max())
        maxima = field == cv.dilate(field, np.ones((5, 5), "uint8"))
        rank = 1 + int(((field > inside) & maxima).sum())
    return [
        peak / limit,
        count(mask, truth),
        rank,
        None if inside is None else inside / limit,
    ]


def check(root, keys):
    model = DenseRescue(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    rows = {}
    for key in keys:
        path = root / "test" / (key + ".png")
        image = read(path)
        fields = model.fields(image)
        masks = {k: region(v, image.shape[:2]) for k, v in fields.items()}
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[key] = {
            k: diagnostic(v, masks[k], truth, model.limits[k])
            for k, v in fields.items()
        }
    return {"limits": model.limits, "rows": rows}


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
