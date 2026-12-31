"""Measure whether hard healthy backgrounds suppress confounding peaks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import FineContext, render, selected, tiles
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count


def check(root, seed):
    def load(paths):
        return np.stack([tiles(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    models = {
        mode: FineContext.fit(train, seed, negatives=mode)
        for mode in ("uniform", "hard")
    }
    peaks = {mode: model.fields(valid).max((1, 2)) for mode, model in models.items()}
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    rows = {mode: {} for mode in models}
    for i in range(0, len(paths), 16):
        batch = paths[i : i + 16]
        images = load(batch)
        fields = {mode: model.fields(images) for mode, model in models.items()}
        for j, path in enumerate(batch):
            group = path.parent.name
            key = group + "/" + path.stem
            masks = {
                mode: selected(value[j], peaks[mode].max())
                for mode, value in fields.items()
            }
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            for mode, mask in masks.items():
                rows[mode][key] = (
                    count(render(mask, shape), truth)
                    if mask.any()
                    else [int(truth.sum()), 0, 0]
                )
    results = {}
    for mode, r in rows.items():
        results[mode] = {
            g: score(r, g)
            for g in ("logical_anomalies", "structural_anomalies", "combined")
        }
        results[mode]["alerts"] = {k: v for k, v in r.items() if v[2]}
        results[mode]["validation_peaks"] = peaks[mode].tolist()
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        print(
            json.dumps([root.name, check(root, int(sys.argv[1]))], allow_nan=False),
            flush=True,
        )
