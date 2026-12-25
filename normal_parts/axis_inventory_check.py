"""Evaluate count checks on top of frozen paired and compact predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .axis_inventory import AxisInventory
from .data import load_normals, read
from .logical_scan_results import summarize


def run(root, seed, cache=None):
    base = json.loads(Path("normal_parts_set_balance_results.json").read_text())[
        str(seed)
    ]["images"]
    prior = {key: [t, *m.get("restore", [0, 0])] for key, (t, m) in base.items()}
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if cache is None:
        detector = learn_landmarks(train, seed, refine=True)

        def locate(im):
            return np.column_stack(detector.locate(im))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    else:
        rows = cache
    model = AxisInventory.learn(train, val, rows, seed)
    if model is None:
        raise ValueError("No paired relation")
    baseline = (
        prior
        | json.loads(Path("normal_parts_axis_balance_results.json").read_text())[
            str(seed)
        ]["changes"]["ranked"]
    )
    changes = {k: {} for k in ("raw", "unchecked", "overlap", "verified")}
    for key, (t, _, p) in prior.items():
        if p:
            continue
        path = root / "test" / (key + ".png")
        im = read(path)
        row = locate(im) if cache is None else cache[path.parent.name][int(path.stem)]
        masks = model.masks(im, row)
        if not any(m.any() for m in masks.values()):
            continue
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        if truth.sum() != t:
            raise ValueError(key)
        for k, m in masks.items():
            if m.any():
                changes.setdefault(k, {})[key] = [
                    t,
                    int((truth & m).sum()),
                    int(m.sum()),
                ]
    return {
        "fit": model.evidence,
        "changes": changes,
        "reports": {
            "paired": summarize(baseline),
            **{k: summarize(baseline | v) for k, v in changes.items()},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed), separators=(",", ":"), allow_nan=False))
