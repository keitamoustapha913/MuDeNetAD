"""Check residual object proposals on all images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .logical_scan_check import count
from .mobile_parts import movement_region
from .moving_length import MovingLength
from .moving_types import MovingTypes
from .residual_object import ResidualObject
from .role_vacancy_check import GROUPS


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    rows = {"radius": getattr(detector, "radius", 3)}
    for key, images in (("train", train), ("val", val)):
        rows[key] = np.stack([np.column_stack(detector.locate(im)) for im in images])
    length = MovingLength.learn(train, val, rows, seed, spare_limit=1.0)
    region = movement_region(train, rows["train"][:, :-1, :2], length.radius, seed)
    types = MovingTypes.learn(train, val, seed)
    model = ResidualObject.learn(detector, length, types, region, val)
    if model is None:
        raise ValueError("No compatible motif model")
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
        "limits": model.limits,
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
