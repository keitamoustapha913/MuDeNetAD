"""Measure surface proposals independently of the preceding anomaly detector."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .stroke_surface import StrokeSurface


def run(root, seed, broad=False, net=None):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = (
        StrokeSurface.learn(train, val, seed, broad=broad)
        if net is None
        else StrokeSurface.calibrate(net, train, val)
    )
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            masks = model.masks(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                {k: count(m, truth) for k, m in masks.items() if m.any()},
            ]
    return {
        "limits": {k: v.tolist() for k, v in model.limits.items()},
        "images": images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--broad", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.root, args.seed, args.broad),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
