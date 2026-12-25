"""Refit normal object and shape models and measure their joint predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .mobile_repair import MobileRepair
from .role_vacancy_check import GROUPS
from .scale_match import ScaleMatch
from .scale_transfer import ScaleTransfer


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    prior = MobileRepair.learn(train, val, seed)
    if prior.scan.route != "mobile":
        raise ValueError("This comparison requires mobile landmarks")
    model = ScaleTransfer.learn(train, val, prior.scan.base.types, seed)
    if model is None:
        raise ValueError("Could not isolate a recurring component")
    matcher = ScaleMatch.learn(model, prior.scan.base.types, train, val)
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            before = prior.predict(image)
            scale = model.predict(image)
            outputs = {"union": before | scale}
            outputs.update(
                {k: before | mask for k, mask in matcher.masks(image).items()}
            )
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                k: count(mask, truth) for k, mask in outputs.items()
            }
    return {"validation": matcher.limit, "train": matcher.train_limit, "images": images}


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
