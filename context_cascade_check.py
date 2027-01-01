"""Refit both stages and score live proposals on every previously empty photo."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_mass import SurfaceCascade
from context_mass_check import inventory, load_mask, read, score, views
from moving_modes_report import summary


def measurements(root, seed):
    rows = inventory(seed)
    train, valid = [
        views(sorted((root / group / "good").glob("*.png")))
        for group in ("train", "validation")
    ]
    model = SurfaceCascade(train, valid, seed)
    for k, (n, _, p) in rows.items():
        if p:
            continue
        path = root / "test" / (k + ".png")
        image = read(path)
        empty = np.zeros(image.shape[:2], bool)
        mask = model.refine(image, empty)
        group = path.parent.name
        truth = load_mask(root, group, path, empty.shape) if group != "good" else empty
        if n != truth.sum():
            raise ValueError(k)
        rows[k] = score(mask, truth)
    return rows


def check(root, seed):
    return summary(measurements(root, seed))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if "--counts" in sys.argv:
        rows = {s: measurements(Path(sys.argv[1]), s) for s in (42, 7)}
        print(json.dumps(rows, separators=(",", ":")))
    else:
        for seed in (42, 7):
            print(seed, check(Path(sys.argv[1]), seed), flush=True)
