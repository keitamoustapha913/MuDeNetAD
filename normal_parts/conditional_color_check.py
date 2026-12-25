"""Check conditional color proposals on all images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .color_corruption import ColorCorruption
from .conditional_color import ConditionalColor
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    models = {
        name: ConditionalColor.learn(train, val, seed, neural=flag)
        for name, flag in [("direct", False), ("neural", True)]
    }
    color = ColorCorruption.learn(train, val, seed)
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            support = color.predict(im)
            outputs = {
                name + "_" + k: m
                for name, model in models.items()
                for k, m in model.masks(im, support).items()
            }
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                k: count(mask, truth) for k, mask in outputs.items()
            }
    return {
        "limits": {k: dict(peak=m.limit, **m.thresholds) for k, m in models.items()},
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
