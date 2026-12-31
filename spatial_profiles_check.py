"""Compare region distributions from raw appearance and neural response profiles."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import Compatibility, cells
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from spatial_profiles import measure, profiles, project, regions


def check(root):
    def load(paths):
        return np.stack([cells(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    paths = [
        p
        for group in ("good", "logical_anomalies", "structural_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    query = load(paths)
    shape = read(paths[0]).shape[:2]
    models = {}
    for seed in (None, 42, 7):
        if seed is None:
            data = (
                (train - train.mean((0, 1, 2))) / train.std((0, 1, 2)).clip(0.005)
            ).mean(0)
        else:
            data = profiles(Compatibility.fit(train, seed, False), train)
        labels = regions(data)
        for margin in (0.0, 0.3):
            values = measure(labels, train, valid, query, margin)
            name = ("raw" if seed is None else str(seed)) + (
                "_core" if margin else "_whole"
            )
            models[name] = (labels, values, {})
    for i, path in enumerate(paths):
        masks = {
            name: project(labels, values[i], shape)
            for name, (labels, values, _) in models.items()
        }
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        for key, mask in masks.items():
            models[key][-1][group + "/" + path.stem] = count(mask, truth)
    out = {}
    for name, (labels, values, rows) in models.items():
        out[name] = {
            "sizes": np.bincount(labels.flatten()).tolist(),
            **{
                g: score(rows, g)
                for g in ("logical_anomalies", "structural_anomalies", "combined")
            },
            "alerts": {k: v for k, v in rows.items() if v[2]},
        }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
