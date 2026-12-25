"""Compare fragment and centerline alignment."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .axis_refinement import AxisRefinement
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def check(root, seed):
    model = AxisRefinement.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model.prior.prior.prior.prior.model is None:
        raise ValueError("This comparison requires repeated components")
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            outputs = model.masks(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                k: count(mask, truth) for k, mask in outputs.items()
            }
    return {
        "curve": model.prior.limit,
        "limits": model.prior.prior.limits.tolist(),
        "calibration": [
            model.prior.prior.prior.prior.model.short,
            model.prior.prior.prior.prior.model.weak,
        ],
        "span": [
            model.prior.prior.prior.prior.model.atlas.start,
            model.prior.prior.prior.prior.model.atlas.end,
        ],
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
