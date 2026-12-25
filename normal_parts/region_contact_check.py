"""Compare contact between learned materials and inventory confirmation."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .region_contact import RegionContact
from .role_vacancy_check import GROUPS


def check(root, seed):
    model = RegionContact.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model.contact is None:
        raise ValueError("This comparison requires learned regions")
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            outputs = model.masks(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = {
                k: count(mask, truth) for k, mask in outputs.items()
            }
    return {
        "spread": model.contact.spread.tolist(),
        "pairs": model.contact.pairs.tolist(),
        "limits": model.contact.limits.tolist(),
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
