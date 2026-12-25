"""Measure added detections and false positives from three foreground estimates."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .scale_match import ScaleScan
from .texture_residual import TextureResidual


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    prior = ScaleScan.learn(train, val, seed)
    scan = prior.prior.scan
    if scan.route != "mobile":
        raise ValueError("This comparison requires mobile landmarks")
    model = TextureResidual.learn(train, val, scan.detector, scan.base, seed)
    if model is None:
        raise ValueError("Could not isolate recurring parts")
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            before = prior.predict(im)
            row = np.column_stack(scan.detector.locate(im))
            masks = model.masks(im, row)
            outputs = {"prior": before}
            for name, mask in masks.items():
                outputs[name] = before | mask
                outputs[name + "_fallback"] = before if before.any() else mask
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                k: count(mask, truth) for k, mask in outputs.items()
            }
    return {"limits": model.limits, "images": images}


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
