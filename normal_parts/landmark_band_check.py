"""Refit band classifiers on normal landmarks and recount candidate masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_band import ComponentPositions, LandmarkBand
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def run(root, seed):
    train, val = [
        load_normals(root / group / "good") for group in ("train", "validation")
    ]
    detector = learn_landmarks(train, seed, refine=True)
    radius = float(detector.radius) * max(train.shape[1:3]) / 96
    components = ComponentPositions(detector, radius)
    model = LandmarkBand.learn(components, train, val, seed, controls=True)
    if model is None:
        raise ValueError("No band examples on learned landmarks")
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            masks, peaks = model.assess(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                peaks,
                {
                    k: count(mask, truth)[1:]
                    for k, mask in masks.items()
                    if mask is not None
                },
            ]
    return {
        "radius": radius,
        "models": {k: m.report() for k, m in model.models.items()},
        "images": images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
