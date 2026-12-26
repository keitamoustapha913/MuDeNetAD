"""Calibrate peak and regional evidence on good photographs only."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .patch_balance import BalancedPatches
from .patch_mass import project, regions
from .warning_cache import paths, score


def experiment(root, seed):
    val = load_normals(root / "validation/good")
    detector = BalancedPatches.learn(load_normals(root / "train/good"), val, seed)
    maxima = [
        {k: float(v.max()) for k, v in regions(detector, im)[1].items()} for im in val
    ]
    limits = {k: max(row[k] for row in maxima) for k in maxima[0]}
    limits["stable"] = detector.limits["raw"]
    images = {}
    for path in paths(root):
        group = path.parent.name
        im = read(path)
        labels, metrics = regions(detector, im)
        metrics["stable"] = metrics["peak"]
        masks = {
            k: project(labels, metrics[k], limit, im.shape[:2])
            for k, limit in limits.items()
        }
        truth = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        images[group + "/" + path.stem] = [
            {k: float(v.max()) for k, v in metrics.items() if k != "stable"},
            {k: score(m, truth) for k, m in masks.items()},
        ]
    return {"validation": maxima, "limits": limits, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in map(int, sys.argv[3:]):
        result = experiment(Path(sys.argv[1]), seed)
        with lzma.open(Path(sys.argv[2]) / f"mass{seed}.json.xz", "wt") as f:
            json.dump(result, f, allow_nan=False)
        print(seed, result["limits"], flush=True)
