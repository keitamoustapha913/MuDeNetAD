"""Check the same reliability rules on the union of empty baseline predictions."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import render
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.logical_scan_check import count
from tile_reliability import Reliable, load


def empty():
    images = set()
    for filename, skip in [("five_fresh_42.txt", 1), ("paired_fresh_7.txt", 0)]:
        for line in Path(filename).read_text().splitlines()[skip:]:
            p, k, _, _, pred, *_ = line.split()
            if int(pred) == 0:
                images.add((p, k))
    return images


def check(root, images):
    model = Reliable(root)
    rows = {}
    for product, key in sorted(images):
        if product != root.name:
            continue
        path = root / "test" / (key + ".png")
        shape = read(path).shape[:2]
        masks, peak, ratio = model.predict(load([path])[0])
        truth = (
            load_mask(root, path.parent.name, path, shape)
            if path.parent.name != "good"
            else np.zeros(shape, bool)
        )
        rows[key] = [
            peak,
            ratio,
            {
                k: count(render(mask, shape), truth)
                for k, mask in masks.items()
                if mask.any()
            },
        ]
    return {"limits": [model.grow, model.valid, model.limit, model.local], "rows": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    images = empty()
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root, images)], allow_nan=False), flush=True)
