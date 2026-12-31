"""Compare learned score refinement with and without boundary information."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import render, selected, tiles
from fine_links import BoundaryNet
from fine_messages import Refine, maps
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count


def check(root, seed):
    def load(paths):
        return np.stack([tiles(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    model = BoundaryNet.fit(train, seed)
    nets = Refine.fit_pair(model, train, seed + 100)
    limits = {key: -np.inf for key in ["raw", *nets]}
    for fields in maps(model, nets, valid):
        for key, f in fields.items():
            limits[key] = max(limits[key], float(f.max()))
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    rows = {}
    for i in range(0, len(paths), 16):
        batch = paths[i : i + 16]
        for path, fields in zip(batch, maps(model, nets, load(batch)), strict=True):
            group = path.parent.name
            key = group + "/" + path.stem
            predicted = {
                name: selected(field, limits[name]) for name, field in fields.items()
            }
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            for name, mask in predicted.items():
                rows.setdefault(name, {})[key] = (
                    count(render(mask, shape), truth)
                    if mask.any()
                    else [int(truth.sum()), 0, 0]
                )
    results = {}
    for name, r in rows.items():
        results[name] = {
            g: score(r, g)
            for g in ("logical_anomalies", "structural_anomalies", "combined")
        }
        results[name]["alerts"] = {k: v for k, v in r.items() if v[2]}
    return {"limits": limits, "results": results}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        print(
            json.dumps([root.name, check(root, int(sys.argv[1]))], allow_nan=False),
            flush=True,
        )
