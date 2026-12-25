"""Measure whether a typical position spans at least two landmark disks."""

import argparse
import json
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals


def can_share(areas, disk):
    return bool(areas) and median(areas) >= 2 * disk


def measure(root, seed):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    radius = round(getattr(model, "radius", 3) * max(train.shape[1:3]) / 96)
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return int((x * x + y * y <= radius * radius).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: measure(r, args.seed) for r in args.roots}))
