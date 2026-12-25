"""Refit the edge network and compare independent normal calibration samples."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fragment_extent import fit
from .growth_calibration import samples


def run(root, seed, model=None):
    if model is None:
        model = fit(load_normals(root / "train/good"), seed, fragments=False)
    val = load_normals(root / "validation/good")
    return samples(val, model, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
