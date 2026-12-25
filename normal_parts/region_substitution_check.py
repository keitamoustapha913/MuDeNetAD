"""Fit normal patch regions and evaluate joint changes in material coverage."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .patch_origin import PatchOrigin
from .region_substitution import RegionSubstitution
from .role_vacancy_check import GROUPS


def run(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    origin = PatchOrigin.learn(train, val, seed)
    model = RegionSubstitution.learn(origin, train, val, seed)
    if model is None:
        return None
    rows = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            results = {
                k: count(m, truth) for k, m in model.masks(image).items() if m.any()
            }
            if results:
                rows[group + "/" + path.stem] = results
    return {
        "limits": {
            j: [
                a.balance.floor.tolist(),
                b.tolist(),
                c.tolist(),
                a.balance.ceiling.tolist(),
                peak.tolist(),
            ]
            for j, (a, b, c, peak) in model.regions.items()
        },
        "images": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            run(Path(sys.argv[1]), int(sys.argv[2])),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
