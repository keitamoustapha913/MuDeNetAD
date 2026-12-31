"""Compare the same learned outputs at three display resolutions."""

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
    model = FineContext.fit(train, seed)
    limit = float(model.fields(valid).max())
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    rows = {i: {} for i in [1, 2, 4]}
    for i in range(0, len(paths), 16):
        batch = paths[i : i + 16]
        fields = model.fields(load(batch))
        for path, field in zip(batch, fields, strict=True):
            group = path.parent.name
            key = group + "/" + path.stem
            mask = selected(field, limit)
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            for width, r in rows.items():
                r[key] = (
                    count(render(mask, shape, width), truth)
                    if mask.any()
                    else [int(truth.sum()), 0, 0]
                )
    results = {}
    for width, r in rows.items():
        results[str(width * 3)] = {
            g: score(r, g)
            for g in ("logical_anomalies", "structural_anomalies", "combined")
        }
        results[str(width * 3)]["alerts"] = {k: v for k, v in r.items() if v[2]}
    return {"limit": limit, "results": results}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        print(
            json.dumps([root.name, check(root, int(sys.argv[1]))], allow_nan=False),
            flush=True,
        )
