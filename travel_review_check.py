"""Use only incoming predicted area for the broad-warning decision."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.live_mobile import gray
from normal_parts.logical_scan_check import count
from travel_review import TravelReview
from vacant_area import interior


def check(root, seed):
    model = TravelReview.fit(load_normals(root / "train/good"), seed)
    if model is None:
        return None
    changed = {}
    for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
        p, key, _, _, _, _, area = line.split()
        if p != root.name or int(area) == 0:
            continue
        path = root / "test" / (key + ".png")
        im = read(path)
        fields = model.options(im, int(area))
        if not fields:
            continue
        fields["exterior"] = interior(gray(im)) & ~model.occupied(im)
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        changed[key] = {k: count(m, truth) for k, m in fields.items()}
    return [model.largest_fraction, model.support.levels, changed]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        runs = {42: check(root, 42)}
        if runs[42] is not None:
            runs[7] = check(root, 7)
        print(json.dumps([root.name, runs], allow_nan=False), flush=True)
