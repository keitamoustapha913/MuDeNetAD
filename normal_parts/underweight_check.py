"""Refit normal mass and erased-fragment evidence without anomaly training."""

import argparse
import json
import lzma
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .frame_offset import FrameOffset
from .partial_erasure import Underweight
from .role_mass import RoleMass


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    rows = np.stack([np.column_stack(detector.locate(im)) for im in train])
    mass = RoleMass.fit(
        SimpleNamespace(frame=FrameOffset.learn(train)),
        train,
        rows,
        float(getattr(detector, "radius", 3)),
        seed,
    )
    detector = Underweight.learn(train, val, mass, seed)
    return dict(limit=detector.limit, **evaluate_detector(root, detector))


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
