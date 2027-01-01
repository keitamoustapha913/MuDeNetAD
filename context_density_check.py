"""Score locally and globally normalized networks with identical seeds."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import calibrate, fit, maps, observe, project, select
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def views(paths):
    return torch.stack([observe(read(p)) for p in paths])


def evaluate(train, valid, test, truth, keys):
    results = {}
    for seed in (42, 7):
        for local in (False, True):
            model = fit(train, seed, local)
            peak, level = calibrate(model, valid)
            rows = {}
            for key, field, mask in zip(keys, maps(model, test), truth, strict=True):
                selected = select(field, peak, level)
                if selected.any():
                    rows[key] = score(project(selected, mask.shape), mask)
            results[f"{seed}_{int(local)}"] = [peak, level, rows]
    return results


def check(root):
    train = views(sorted((root / "train/good").glob("*.png")))
    valid = views(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = views(paths)
    shape = read(paths[0]).shape[:2]
    truth = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]
    keys = [p.parent.name + "/" + p.stem for p in paths]
    return [
        root.name,
        len(train),
        len(valid),
        {key: int(m.sum()) for key, m in zip(keys, truth, strict=True)},
        evaluate(train, valid, test, truth, keys),
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps(check(root), allow_nan=False), flush=True)
