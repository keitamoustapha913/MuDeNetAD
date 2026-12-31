"""Measure whole-scene voting and local alarms on the same images."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import cells
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from profile_vote import predict, resize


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
    results = {}
    for pair in [(42, 7), (13, 31)]:
        models = predict(train, valid, query, pair)
        rows = {key: {} for key in models}
        for i, path in enumerate(paths):
            masks = {name: resize(field[i], shape) for name, field in models.items()}
            group = path.parent.name
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            for name, mask in masks.items():
                rows[name][group + "/" + path.stem] = count(mask, truth)
        results[str(pair[0])] = {}
        for name, measurements in rows.items():
            summary = {
                g: score(measurements, g)
                for g in ("logical_anomalies", "structural_anomalies", "combined")
            }
            if name == "local_first":
                summary["alerts"] = {k: v for k, v in measurements.items() if v[2]}
            results[str(pair[0])][name] = summary
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
