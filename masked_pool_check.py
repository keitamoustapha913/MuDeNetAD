"""Compare learned and random spatial pooling on the same normal-only task."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import cells
from localization_metrics import load_mask
from masked_pool import MaskedPool, maps, residual
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from profile_vote import resize


def check(root):
    def load(paths):
        return np.stack([cells(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = load(paths)
    shape = read(paths[0]).shape[:2]
    predictions = {}
    trials = {}
    for seed, learned in [(42, True), (7, True), (42, False)]:
        model = MaskedPool.fit(train, seed, learned=learned)
        z, y = model.reconstruct(valid)
        x, p = model.reconstruct(test)
        labels = model.groups()
        key = str(seed) if learned else "random"
        v = residual(z, y, model.grid)
        q = residual(x, p, model.grid)
        trials[key] = {
            "areas": np.bincount(labels.flatten(), minlength=8).tolist(),
            "normal_mse": float(v.mean()),
            "mean_mse": float(np.mean(z**2)),
            "shuffled_mse": float(np.mean((z - np.roll(y, 1, axis=0)) ** 2)),
        }
        predictions[key] = maps(v, q, labels)
        if seed == 42 and learned:
            predictions["mean"] = maps(
                residual(z, 0, model.grid), residual(x, 0, model.grid), labels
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
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
