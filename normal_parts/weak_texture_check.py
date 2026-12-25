"""Evaluate faint texture predictions on all test images."""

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
from .role_vacancy_check import GROUPS
from .weak_texture import WeakTexture


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    if detector is None:
        raise ValueError("No compatible landmarks")
    points = np.stack([detector.locate(im)[0][:-1, :2] for im in train])
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    with torch.random.fork_rng(devices=[]):
        region = movement_region(train, points, radius, seed)
    if region is None:
        raise ValueError("No movement region")
    model = WeakTexture.learn(train, val, region, radius, seed)
    if model is None:
        raise ValueError("Insufficient movement region")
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
                k: count(mask, truth) if mask is not None else [int(truth.sum()), 0, 0]
                for k, mask in outputs.items()
            }
    return {
        "box": cv.boundingRect(region.astype("uint8")),
        "copy": float(model.copied.limit),
        "wave": model.wave.limit,
        "brightness": model.wave.brightness,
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
