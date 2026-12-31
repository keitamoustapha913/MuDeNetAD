"""Compare fixed partitions and data-selected partitions on the same images."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import Compatibility, cells
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from profile_selection import select
from spatial_profiles import measure, profiles, project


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
    models = {}
    results = {}
    for pair in [(42, 7), (13, 31)]:
        a, b = [profiles(Compatibility.fit(train, seed, False), train) for seed in pair]
        maps, scores = select(a, b)
        selected = {
            name: max(scores, key=lambda k: scores[k][name])
            for name in ("agreement", "separation", "smoothed")
        }
        selected["fixed"] = 4
        tag = str(pair[0])
        results[tag] = {"scores": scores, "selected": selected, "results": {}}
        for k in sorted(set(selected.values())):
            labels = maps[k]
            values = measure(labels, train, valid, query, 0.3)
            models[tag, k] = (labels, values, {})
    for i, path in enumerate(paths):
        masks = {
            name: project(labels, values[i], shape)
            for name, (labels, values, _) in models.items()
        }
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        for key, mask in masks.items():
            models[key][-1][group + "/" + path.stem] = count(mask, truth)
    for (tag, k), (labels, _, rows) in models.items():
        results[tag]["results"][k] = {
            "sizes": np.bincount(labels.flatten()).tolist(),
            **{
                g: score(rows, g)
                for g in ("logical_anomalies", "structural_anomalies", "combined")
            },
            "alerts": {k: v for k, v in rows.items() if v[2]},
        }
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
