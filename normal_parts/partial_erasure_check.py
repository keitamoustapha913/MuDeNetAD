"""Refit normal landmark color and localize artificially removed fragments."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .landmark_support import CenterColor
from .landmark_targets import correspondence
from .partial_erasure import Erasure


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    points = correspondence(np.stack([detector.locate(im)[0][:-1] for im in train]))
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    table = CenterColor.learn(train, points, radius, seed).table()
    model = Erasure.learn(train, val, table, seed)
    return evaluate_detector(root, model)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = run(args.root, args.seed)
    with lzma.open(args.out / f"{args.seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
