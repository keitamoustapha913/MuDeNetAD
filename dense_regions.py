"""Calibrate total evidence in connected regions of the learned location grid."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import Compatibility, calibrated, cells
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count


def strength(field, floor):
    n, labels = cv.connectedComponents(np.uint8(field > floor))
    mass = np.bincount(labels.ravel(), weights=(field - floor).ravel(), minlength=n)
    mass[0] = 0
    return mass[labels]


def thresholds(fields, quantile):
    floor = float(np.quantile(fields, quantile))
    limit = max(float(strength(field, floor).max()) for field in fields)
    return floor, limit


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
    h, w = read(paths[0]).shape[:2]
    models = {}
    for seed in (42, 7):
        model = Compatibility.fit(train, seed, False)
        val = model.maps(valid)
        calibration, _ = calibrated(val, val)
        fields, _ = calibrated(val, model.maps(query))
        for fraction in (0.99, 0.995, 0.999):
            models[seed, fraction] = (fields, *thresholds(calibration, fraction), {})
    for i, path in enumerate(paths):
        masks = {}
        for key, (fields, floor, limit, _) in models.items():
            active = strength(fields[i], floor) > limit
            masks[key] = cv.resize(np.float32(active), (w, h)) > 0.5
        group = path.parent.name
        truth = (
            load_mask(root, group, path, (h, w))
            if group != "good"
            else np.zeros((h, w), bool)
        )
        for key, mask in masks.items():
            models[key][-1][group + "/" + path.stem] = count(mask, truth)
    out = {}
    for (seed, fraction), (_, floor, limit, rows) in models.items():
        out.setdefault(seed, {})[fraction] = {
            "floor": floor,
            "limit": limit,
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
