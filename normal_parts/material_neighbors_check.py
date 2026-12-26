"""Evaluate surrounding material predictions without anomaly labels during fitting."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .material_neighbors import (
    JointCalibration,
    LocalCalibration,
    MaterialNeighbors,
    ObservedRange,
    PixelCalibration,
)

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    methods = parser.add_mutually_exclusive_group()
    for flag, kind in [
        ("--local", LocalCalibration),
        ("--joint", JointCalibration),
        ("--pixel", PixelCalibration),
        ("--range", ObservedRange),
    ]:
        methods.add_argument(flag, dest="method", action="store_const", const=kind)
    parser.set_defaults(method=MaterialNeighbors)
    args = parser.parse_args()
    root, seed = args.root, args.seed
    model = args.method.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = evaluate_detector(root, model)
    print(model.limits, flush=True)
    with lzma.open(args.out / f"{root.name}-{seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
