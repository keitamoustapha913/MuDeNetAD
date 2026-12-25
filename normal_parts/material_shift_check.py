"""Recount color and intensity proposals independently of the earlier detector."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .material_shift import MaterialShift
from .role_vacancy_check import GROUPS


def check(root, seed, color):
    model = MaterialShift.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        color=color,
    )
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask = model.predict(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = count(mask, truth)
    return {"limit": model.limit, "color": color, "seed": seed, "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--gray", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.seed, not args.gray), allow_nan=False))
