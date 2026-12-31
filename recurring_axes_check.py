"""Measure grid discovery, exposure and scale sensitivity, and real gap outlines."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from divider_presence import Presence
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.grid_instances import lattice
from normal_parts.live_grid import shrink
from normal_parts.logical_scan_check import count
from normal_parts.scene_orientation import SceneOrientation
from recurring_axes import discover, periodic_peaks


def as_list(axes):
    if axes is not None and all(a is not None for a in axes):
        return [a.tolist() for a in axes]


def inspect(root, axes, seed):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    model = Presence.fit(train, valid, axes, seed)
    if model is None:
        return None
    orientation = SceneOrientation.fit(train)
    rows = {}
    total = 0
    for path in sorted(root.glob("test/*/*.png")):
        total += 1
        image, turn = orientation.align(read(path))
        mask = np.rot90(model.predict(image), -turn)
        if mask.any():
            group = path.parent.name
            truth = (
                load_mask(root, group, path, mask.shape)
                if group != "good"
                else np.zeros_like(mask)
            )
            rows[group + "/" + path.stem] = count(mask, truth)
    return {"total": total, "proposals": rows}


def variants(a, b):
    yield "original", a, b
    yield "dim", np.rint(a / 2).astype("B"), np.rint(b / 2).astype("B")
    yield "rotated", np.rot90(a, axes=(1, 2)), np.rot90(b, axes=(1, 2))

    def smaller(x):
        return np.stack(
            [
                cv.resize(i, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
                for i in x
            ]
        )

    yield "quarter_size", smaller(a), smaller(b)


def run(root):
    def load(group):
        return np.stack(
            [shrink(read(p)) for p in sorted((root / group / "good").glob("*.png"))]
        )

    train, valid = load("train"), load("validation")
    for name, a, b in variants(train, valid):
        avg = a.mean(0)
        record = {
            "fixed": as_list(lattice(avg, 15, 20)),
            "periodic": as_list([periodic_peaks(avg.min(2).mean(i)) for i in (0, 1)]),
        }
        for seed in [42, 7]:
            axes = discover(a, b, seed)
            record[str(seed)] = as_list(axes)
            if name == "original" and axes is not None:
                record["gaps" + str(seed)] = inspect(root, axes, seed)
        print(root.name, name, json.dumps(record), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in map(Path, sys.argv[1:]):
        run(root)
