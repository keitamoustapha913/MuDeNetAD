"""Measure unordered set consistency and the associated missing-material masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_results import summarize
from .set_balance import BalancedParts
from .set_context_check import auc


def evaluate(root, seed):
    model = BalancedParts.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model is None:
        return {"accepted": False}
    images = {}
    metrics = {}
    raw = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            key = group + "/" + path.stem
            masks, values = model.inspect(im)
            for name, value in values.items():
                raw.setdefault(name, {}).setdefault(group, []).append(value)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            counts = {}
            for name, mask in masks.items():
                counts[name] = [int((mask & truth).sum()), int(mask.sum())]
                metrics.setdefault(name, {})[key] = [int(truth.sum()), *counts[name]]
            images[key] = [int(truth.sum()), {k: v for k, v in counts.items() if v[1]}]
    results = model.validation.copy()
    for name, a in raw.items():
        results[name]["auc"] = auc(a["good"], a["logical_anomalies"])
    return {
        "accepted": True,
        "count": model.search.count,
        "validation": results,
        "images": images,
        "reports": {k: summarize(v) for k, v in metrics.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(args.root, args.seed), separators=(",", ":"), allow_nan=False
        )
    )
