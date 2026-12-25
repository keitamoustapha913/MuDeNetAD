"""Measure region composition alarms and their overlaps on the held-out split."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .mixture import colors
from .patch_origin import PatchOrigin, inputs
from .region_balance import RegionBalance
from .role_vacancy_check import GROUPS


def run(root, seed, features=inputs):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    origin = PatchOrigin.learn(train, val, seed)
    model = RegionBalance.learn(origin, train, val, seed, features)
    if model is None:
        return None
    rows = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            z = model.score(features(image))
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            results = {}
            for name, active in zip(
                ("network", "mean", "joint", "either"),
                [
                    *list((z > model.limits).T),
                    (z > model.limits).all(1),
                    (z > model.limits).any(1),
                ],
                strict=True,
            ):
                mask = (
                    cv.resize(np.float32(active[model.labels]), image.shape[1::-1])
                    > 0.5
                )
                if mask.any():
                    results[name] = count(mask, truth)
            if results:
                rows[group + "/" + path.stem] = results
    return {"limits": model.limits.tolist(), "images": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            run(
                Path(sys.argv[1]),
                int(sys.argv[2]),
                colors if "--color" in sys.argv else inputs,
            ),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
