"""Measure masked inventory prediction against a healthy average."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import cells
from localization_metrics import load_mask
from moving_groups import Appearance
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from occupancy_completion import Occupancy
from profile_vote import resize
from stable_appearance import StableAppearance


def check(root, encoder=Appearance):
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
        model = Occupancy(train, valid, seed, encoder=encoder)
        predictions[str(seed)] = model.predict(test)
        trials[str(seed)] = model.diagnostics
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
    stable = sys.argv[1:2] == ["--stable"]
    for root in map(Path, sys.argv[2:] if stable else sys.argv[1:]):
        print(
            json.dumps(
                [root.name, check(root, StableAppearance if stable else Appearance)],
                allow_nan=False,
            ),
            flush=True,
        )
