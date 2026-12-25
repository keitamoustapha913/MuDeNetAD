"""Evaluate texture training with and without compact distractors."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .attachment_transfer import AttachmentTransfer
from .data import load_normals, read
from .logical_scan_check import count
from .moving_types import MovingTypes
from .role_vacancy_check import GROUPS


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    types = MovingTypes.learn(train, val, seed)
    models = {
        name: AttachmentTransfer.learn(
            train, val, detector, types, seed, exclude=exclude
        )
        for name, exclude in [("all", False), ("excluded", True)]
    }
    if any(v is None for v in models.values()):
        raise ValueError("No compatible attachment model")
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            outputs = {k: m.predict(im) for k, m in models.items()}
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
        "limit": models["excluded"].limit,
        "calibration": {k: vars(m.end) for k, m in models.items()},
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
