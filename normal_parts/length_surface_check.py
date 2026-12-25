"""Refit the entire scan and measure decisions at conflicting length alarms."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .length_surface import LengthSurface
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def check(root, seed):
    model = LengthSurface.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model.finish is None:
        raise ValueError("This comparison requires mobile surfaces")
    images = {}
    evidence = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            outputs, details = model.masks(im)
            key = group + "/" + path.stem
            if details is not None:
                evidence[key] = details
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[key] = {k: count(mask, truth) for k, mask in outputs.items()}
    return {"limits": model.limits, "evidence": evidence, "images": images}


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
