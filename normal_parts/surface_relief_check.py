"""Fit normal landmarks and measure surface recovery on empty region predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .evidence_context_results import verify
from .logical_scan_results import summarize
from .surface_relief import MODES, SurfaceRelief


def evaluate(root, seed):
    rows = verify(
        json.loads(Path("normal_parts_evidence_context_results.json").read_text()),
        Path("."),
    )[root.name][str(seed)]
    previous = json.loads(Path("normal_parts_region_lines_results.json").read_text())[
        str(seed)
    ]
    rows.update(previous["changes"]["color"])
    if summarize(rows) != previous["reports"]["color"]:
        raise ValueError("Different starting predictions")
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    fitted = SurfaceRelief.learn(detector, train, val, seed)
    changes = {k: {} for k in MODES}
    for key, (t, _, p) in rows.items():
        if p:
            continue
        path = root / "test" / (key + ".png")
        im = read(path)
        masks = fitted.masks(im)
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
                changes[k][key] = [t, int((truth & m).sum()), int(m.sum())]
    return {
        "radius": fitted.radius,
        "limits": fitted.limits.tolist(),
        "changes": changes,
        "reports": {k: summarize(rows | v) for k, v in changes.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            evaluate(args.root, args.seed), separators=(",", ":"), allow_nan=False
        )
    )
