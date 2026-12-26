"""Fit normal repeated landmarks and test axial deformation localization."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .axial_detail import AxialDetail
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .landmark_support import CenterColor
from .landmark_targets import correspondence


def run(root, seed, table=None, *, mirror=False):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if table is None:
        detector = learn_landmarks(train, seed, refine=True)
        points = correspondence(np.stack([detector.locate(im)[0][:-1] for im in train]))
        radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
        table = CenterColor.learn(train, points, radius, seed).table()
    model = AxialDetail.learn(train, val, table, seed, mirror=mirror)
    if model is None:
        raise ValueError("No recurring extension")
    return dict(end=model.end, **evaluate_detector(root, model))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    data = run(args.root, args.seed, mirror=args.mirror)
    with lzma.open(args.out / f"{args.seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
