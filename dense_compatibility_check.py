"""Compare spatial and contextual compatibility under identical substitutions."""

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
            fields, limit = calibrated(net.maps(valid), net.maps(query))
            rows = {}
            for path, field in zip(paths, fields, strict=True):
                mask = cv.resize(field, (w, h)) > limit
                group = path.parent.name
                truth = (
                    load_mask(root, group, path, (h, w))
                    if group != "good"
                    else np.zeros((h, w), bool)
                )
                rows[group + "/" + path.stem] = count(mask, truth)
            output[seed]["context" if context else "position"] = {
                "limit": limit,
                **{
                    g: score(rows, g)
                    for g in ("logical_anomalies", "structural_anomalies", "combined")
                },
            }
    return output


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
