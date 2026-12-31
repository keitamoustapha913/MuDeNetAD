"""Measure outlining separately from the healthy validation alarm threshold."""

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


def grow(field, limit, floor):
    """Retain only regions containing a cell above the stricter limit."""
    if floor > limit:
        raise ValueError("Growth threshold exceeds the alarm threshold")
    severe = field > limit
    if not severe.any():
        return severe
    n, labels = cv.connectedComponents(np.uint8(field > floor))
    keep = np.zeros(n, bool)
    keep[labels[severe]] = True
    return keep[labels]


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
    output = {}
    for seed in (42, 7):
        output[seed] = {}
        for context in (False, True):
            net = Compatibility.fit(train, seed, context)
            val = net.maps(valid)
            fields, limit = calibrated(val, net.maps(query))
            calibrated_val, _ = calibrated(val, val)
            thresholds = {
                "strict": limit,
                "half": limit * 0.5,
                "quantile": float(np.quantile(calibrated_val, 0.995)),
            }
            all_rows = {name: {} for name in thresholds}
            for path, field in zip(paths, fields, strict=True):
                full = cv.resize(field, (w, h))
                masks = {
                    name: grow(full, limit, floor) for name, floor in thresholds.items()
                }
                group = path.parent.name
                truth = (
                    load_mask(root, group, path, (h, w))
                    if group != "good"
                    else np.zeros((h, w), bool)
                )
                for name, mask in masks.items():
                    all_rows[name][group + "/" + path.stem] = count(mask, truth)
            output[seed]["context" if context else "position"] = {
                name: {
                    "threshold": thresholds[name],
                    **{
                        g: score(rows, g)
                        for g in (
                            "logical_anomalies",
                            "structural_anomalies",
                            "combined",
                        )
                    },
                }
                for name, rows in all_rows.items()
            }
    return output


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
