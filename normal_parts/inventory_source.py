"""Identify the decision behind each inventory alarm before later corrections."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .dual_inventory import DualInventory, select
from .paired_extent import lengths
from .warning_cache import paths, score


def inspect(model, im):
    masks = model.masks(im)
    action = select({k for k, m in masks.items() if m.any()}, model.axis is not None)
    if action == "prior" or not masks[action].any():
        return None
    row = np.column_stack(model.detector.locate(im))
    axis = model.axis
    views, _ = axis.rank.observe(im, row, axis.pose.radius, axis.bounds[0])
    sizes = lengths(axis.endpoint, views[None])[0]
    return action, masks[action], row.round(3).tolist(), sizes.tolist()


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = DualInventory.learn(train, val, seed, check_surplus=True)
    records = {}
    for path in paths(root):
        im = read(path)
        v = inspect(model, im)
        if v is None:
            continue
        name, mask, row, sizes = v
        truth = (
            load_mask(root, path.parent.name, path, mask.shape)
            if path.parent.name != "good"
            else np.zeros_like(mask)
        )
        records[path.parent.name + "/" + path.stem] = [
            name,
            score(mask, truth),
            row,
            sizes,
        ]
    return {
        "minimum": model.minimum,
        "limits": model.surplus.limits,
        "expected": model.axis.expected.tolist(),
        "tolerance": model.axis.tolerance,
        "images": records,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    record = run(Path(sys.argv[2]), seed)
    with lzma.open(Path(sys.argv[3]) / f"source_{seed}.json.xz", "xt") as f:
        json.dump(record, f, allow_nan=False)
