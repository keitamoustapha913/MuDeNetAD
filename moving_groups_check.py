"""Measure appearance-dependent vs stationary membership and conditional prediction."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import cells
from localization_metrics import load_mask
from moving_groups import run
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from profile_vote import resize


def check(root, disjoint=False):
    def load(paths):
        return np.stack([cells(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = load(paths)
    shape = read(paths[0]).shape[:2]
    predictions = {}
    trials = {}
    for seed in [42, 7]:
        predictions[str(seed)], trials[str(seed)] = run(
            train, valid, test, seed, disjoint
        )
    rows = {k: {m: {} for m in methods} for k, methods in predictions.items()}
    for i, path in enumerate(paths):
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        for k, methods in predictions.items():
            for method, batch in methods.items():
                mask = resize(batch[i], shape)
                rows[k][method][group + "/" + path.stem] = count(mask, truth)
    summary = {}
    for k, methods in rows.items():
        summary[k] = {
            m: {
                g: score(r, g)
                for g in ("logical_anomalies", "structural_anomalies", "combined")
            }
            for m, r in methods.items()
        }
        for m, r in methods.items():
            summary[k][m]["alerts"] = {key: v for key, v in r.items() if v[2]}
    return {"validation": trials, "results": summary}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    disjoint = sys.argv[1:2] == ["--disjoint"]
    for root in map(Path, sys.argv[2:] if disjoint else sys.argv[1:]):
        print(
            json.dumps([root.name, check(root, disjoint)], allow_nan=False), flush=True
        )
