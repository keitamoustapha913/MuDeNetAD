"""Compare peak, summed response and learned region ranking on identical masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import FineContext, render, tiles
from fine_proposals import RegionRanker, proposals, training_rows
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count


def check(root, seed):
    def load(paths):
        return np.stack([tiles(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    model = FineContext.fit(train, seed, negatives="hard")
    x, y = training_rows(model, train, seed)
    ranker = RegionRanker.fit(x, y, seed)
    reference = model.reference.permute(1, 2, 0).numpy()
    spread = model.spread.permute(1, 2, 0).numpy()

    def process(images):
        for image, field in zip(images, model.fields(images), strict=True):
            ids, features = proposals(field, image, reference, spread)
            yield ids, ranker.scores(features)

    names = ["peak", "mass", "learned"]
    limits = {k: -np.inf for k in names}
    for _, scores in process(valid):
        for name, value in scores.items():
            if len(value):
                limits[name] = max(limits[name], float(value.max()))
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    rows = {name: {} for name in names}
    for i in range(0, len(paths), 16):
        batch = paths[i : i + 16]
        for path, (ids, scores) in zip(batch, process(load(batch)), strict=True):
            group = path.parent.name
            key = group + "/" + path.stem
            masks = {k: np.r_[False, v > limits[k]][ids] for k, v in scores.items()}
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            for name, mask in masks.items():
                rows[name][key] = (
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
    return {
        "limits": limits,
        "positive": int(y.sum()),
        "total": len(y),
        "results": results,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        print(
            json.dumps([root.name, check(root, int(sys.argv[1]))], allow_nan=False),
            flush=True,
        )
