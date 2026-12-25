"""Measure the effect of normal negatives and component-specific calibration."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .component_shadow import ComponentShadow
from .data import load_normals, read
from .logical_scan_check import count
from .nested import CountNet
from .patch_origin import appearances
from .role_vacancy_check import GROUPS


def run(root, seed, cache=None):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    if cache is None:
        detector = learn_landmarks(train, seed, refine=True)

        def locate(im):
            return np.column_stack(detector.locate(im))

        rows = {
            "radius": detector.radius,
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    else:
        rows = cache
    radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
    features = np.stack(
        [
            appearances(im, row, radius)
            for im, row in zip(train, rows["train"], strict=True)
        ]
    )
    inventory = CountNet.discover(features, seed)
    models = {
        k: ComponentShadow.learn(
            inventory, radius, train, val, rows, seed, hard=k == "hard"
        )
        for k in ("hard", "uniform")
    }
    images = {}
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            im = read(path)
            row = locate(im) if cache is None else rows[group][i]
            masks = {
                f"{name}_{rule}_{key}": m
                for name, model in models.items()
                for rule, proposals in model.proposals(im, row).items()
                for key, m in proposals.items()
                if m.any()
            }
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                {k: count(m, truth) for k, m in masks.items()},
            ]
    return {
        "radius": radius,
        "inventory": inventory.expected.tolist(),
        "limits": {k: [m.held.tolist(), m.full.tolist()] for k, m in models.items()},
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
