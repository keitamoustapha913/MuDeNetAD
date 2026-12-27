"""Measure full-frame filament proposals before combining with any prior detector."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .filament import Filament, SpatialFilament
from .warning_cache import paths, score


def collect(root, seeds, spatial=False):
    method = SpatialFilament if spatial else Filament
    train, val = [
        load_normals(root / split / "good") for split in ("train", "validation")
    ]
    models = [method.learn(train, val, seed) for seed in seeds]
    rows = {}
    for path in paths(root):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        values, masks = zip(*(m.propose(im) for m in models), strict=True)
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[key] = [
            values,
            *[score(mask, truth) for mask in (*masks, masks[0] & masks[1])],
        ]
    return {
        "spatial": spatial,
        "seeds": seeds,
        "limits": [m.limit for m in models],
        "images": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    record = collect(
        Path(sys.argv[1]), tuple(map(int, sys.argv[3:5])), "--spatial" in sys.argv
    )
    with lzma.open(sys.argv[2], "wt") as stream:
        json.dump(record, stream, allow_nan=False)
    print(sys.argv[1], record["limits"], flush=True)
