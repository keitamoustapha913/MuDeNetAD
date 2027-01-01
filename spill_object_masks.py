"""Refit overlay segmentation and save all proposed masks before area selection."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from normal_parts.data import load_normals, read
from normal_parts.overhang import Overhang
from spill_object import SpillObject
from surface_transfer_masks import encode


def check(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    model = SpillObject.fit(train, valid, seed, wide=True)
    if model is None:
        return [root.name, seed, None]
    old = Overhang.learn(train, valid) if seed == 42 else None
    paths = sorted((root / "test").glob("*/*.png"))
    rows = {}
    control = {}
    for path in paths:
        im = read(path)
        key = path.parent.name + "/" + path.stem
        mask = model.propose(im)
        if mask is not None:
            rows[key] = encode(mask)
        if old is not None:
            other = old.masks(im).get("q95")
            if other is not None:
                control[key] = encode(other)
    return [
        root.name,
        seed,
        [len(paths), model.r, model.limit, model.areas.tolist(), rows, control],
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in map(int, sys.argv[2:]):
        print(json.dumps(check(Path(sys.argv[1]), seed), allow_nan=False), flush=True)
