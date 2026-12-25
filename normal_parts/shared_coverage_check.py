"""Refit region discovery on normals and count all joint shortage proposals."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .patch_origin import PatchOrigin
from .role_vacancy_check import GROUPS
from .shared_coverage import SharedCoverage


def run(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    origin = PatchOrigin.learn(train, val, seed)
    model = SharedCoverage.learn(origin, train, val, seed)
    record = {"reliability": origin.reliable, "fit": None, "images": {}}
    if model is not None:
        record["fit"] = {
            "ids": model.ids,
            "remaining": model.remaining,
            "limits": model.limits.tolist(),
        }
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            masks = model.proposals(im) if model is not None else {}
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            record["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                {k: count(m, truth) for k, m in masks.items()},
            ]
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
