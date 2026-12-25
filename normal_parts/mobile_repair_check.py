"""Refit the two normal surface models and compare their unions per photograph."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .color_corruption import ColorCorruption
from .data import load_normals, read
from .logical_scan_check import count
from .mobile_repair import MobileRepair
from .role_vacancy_check import GROUPS


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = MobileRepair.learn(train, val, seed)
    if not model.outline or not model.color:
        raise ValueError("The comparison requires both surface models")
    uniform = ColorCorruption.learn(train, val, seed, weighted=False)
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            outputs = model.masks(image)
            outputs["uniform"] = outputs["guarded"] | uniform.predict(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                k: count(mask, truth) for k, mask in outputs.items()
            }
    return {
        "limit": model.color.limit,
        "uniform_limit": uniform.limit,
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
