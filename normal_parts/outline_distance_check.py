"""Measure normal subspace reconstructions before combining with other scans."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .outline_distance import OutlineDistance
from .role_vacancy_check import GROUPS


def check(root, rank):
    model = OutlineDistance.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        rank,
    )
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            masks = model.masks(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                k: count(m, truth) for k, m in masks.items()
            }
    return {"limits": model.limits, "rank": rank, "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.rank), allow_nan=False))
