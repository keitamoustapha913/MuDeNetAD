"""Measure patch novelty independently of the earlier scans."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .patch_distribution import PatchDistribution
from .role_vacancy_check import GROUPS


def check(root, seed, width):
    model = PatchDistribution.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        width,
    )
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            masks, peak = model.masks(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                "peak": peak,
                **{k: count(m, truth) for k, m in masks.items()},
            }
    return {"limit": model.limit, "seed": seed, "width": width, "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("width", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.seed, args.width), allow_nan=False))
