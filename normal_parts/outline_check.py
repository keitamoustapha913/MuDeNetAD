"""Compare fixed and predicted silhouettes with an unchanged logical scan."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan import LogicalScan
from .logical_scan_check import count
from .outline_completion import OutlineCompletion
from .role_vacancy_check import GROUPS


def check(root, seed, *, rows=None):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    scan = LogicalScan.learn(train, val, seed, rows=rows)
    if scan.route != "mobile":
        raise ValueError("This comparison requires a mobile scene")
    model = OutlineCompletion.learn(train, val, seed)
    if model is None:
        raise ValueError("No reliable foreground")
    images = {}
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            image = read(path)
            base = scan.predict(image, row=None if rows is None else rows[group][i])
            masks = model.masks(image)
            output = {"base": base, **{k: base | v for k, v in masks.items()}}
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                k: count(v, truth) for k, v in output.items()
            }
    return {
        "threshold": model.threshold,
        "limits": {"_".join(k): v for k, v in model.limits.items()},
        "images": images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(check(args.root, args.seed), separators=(",", ":"), allow_nan=False)
    )
