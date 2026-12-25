"""Evaluate the assembled logical scan on original images, including normal images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .linked_scan import LinkedScan
from .role_vacancy_check import GROUPS


def check(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)

    def locate(im):
        return np.column_stack(detector.locate(im))

    rows = {
        "train": np.stack([locate(im) for im in train]),
        "val": np.stack([locate(im) for im in val]),
        "radius": getattr(detector, "radius", 3),
    }
    model = LinkedScan.learn(train, val, rows, seed)
    if model is None:
        return {}
    result = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            masks = model.masks(image, locate(image))
            if (masks["surface"] & masks["routed"]).any() or not np.array_equal(
                masks["surface"] | masks["routed"], masks["all"]
            ):
                raise ValueError(f"Interruption masks do not partition {path}")
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            result[group + "/" + path.stem] = {
                "truth": int(truth.sum()),
                "area": truth.size,
                **{
                    name: [int((mask & truth).sum()), int(mask.sum())]
                    for name, mask in masks.items()
                },
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in (42, 7)} for r in args.roots},
            allow_nan=False,
        )
    )
