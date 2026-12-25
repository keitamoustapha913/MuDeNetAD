"""Refit both occupancy checks and verify their spatial intersection."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .interior_net import InteriorAgreement, agree
from .logical_scan_check import count
from .moving_types import MovingTypes
from .role_vacancy_check import GROUPS


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = InteriorAgreement.learn(
        MovingTypes.learn(train, val, seed), train, val, seed
    )
    if model is None:
        raise ValueError("No compatible interior fit")
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            a = model.neural.masks(im)["neural"]
            b = model.statistics.masks(im)["joint"]
            c = agree(a, b)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                key: count(m, truth)
                for key, m in [("neural", a), ("joint", b), ("intersection", c)]
            }
    return {
        "limit": model.neural.limit,
        "limits": model.statistics.limits,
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
