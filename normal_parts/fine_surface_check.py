"""Evaluate the fine-scale detector on each split."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .fine_surface import FineSurface, TurnSurface


def run(root, seed, turns=False, detail=False):
    from .stable_detail import StableDetail

    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = (
        StableDetail.learn(train, val)
        if detail
        else (TurnSurface if turns else FineSurface).learn(train, val, seed)
    )
    return evaluate_detector(root, detector)


def evaluate_detector(root, detector):
    data = {
        "limits": detector.limits,
        "images": {},
    }
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            masks = detector.masks(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            data["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                {
                    k: [int((m & truth).sum()), int(m.sum())]
                    for k, m in masks.items()
                    if m.any()
                },
            ]
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--turns", action="store_true")
    mode.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    data = run(args.root, args.seed, args.turns, args.detail)
    with lzma.open(args.out / f"{args.seed}-{args.root.name}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
