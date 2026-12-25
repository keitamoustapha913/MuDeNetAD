"""Measure how a shared correction changes the strip detector on real images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_band import ComponentPositions, LandmarkBand, select
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .shared_offset import SharedOffset, ShiftNet, training


def prepare(root, seed):
    train = load_normals(root / "train/good")
    detector = learn_landmarks(train, seed, refine=True)
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    components = ComponentPositions(detector, radius)
    ref, examples = training(components, train, seed)
    return components, ref, examples


def run(roots, target, seed):
    if (
        len(roots) < 2
        or not 0 <= target < len(roots)
        or len({root.name for root in roots}) != len(roots)
    ):
        raise ValueError("Invalid source or target products")
    fits = [prepare(root, seed) for root in roots]
    components, ref, _ = fits[target]
    sets = [s for _, _, s in fits]
    root = roots[target]
    corrections = {
        "shared": SharedOffset(ref, ShiftNet.fit(sets, seed)),
        "held": SharedOffset(
            ref, ShiftNet.fit(sets[:target] + sets[target + 1 :], seed)
        ),
    }
    train, val = [
        load_normals(root / group / "good") for group in ("train", "validation")
    ]
    model = LandmarkBand.learn(components, train, val, seed)
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            rows = components.locate(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            decisions = {}
            for name, points in {
                "original": rows,
                **{k: c.refine(im, rows) for k, c in corrections.items()},
            }.items():
                masks, peaks = model.at_positions(im, points)
                mask = select(peaks, masks)
                if mask is not None:
                    decisions[name] = count(mask, truth)[1:]
            images[group + "/" + path.stem] = [int(truth.sum()), decisions]
    return {
        "target": root.name,
        "sources": [p.name for i, p in enumerate(roots) if i != target],
        "images": images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("target", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.roots, args.target, args.seed),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
