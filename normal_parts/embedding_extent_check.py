"""Compare local embedding distances and mean patch distances at three scales."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .embedding_extent import EmbeddingExtent
from .logical_scan_check import count
from .patch_origin import PatchOrigin
from .role_vacancy_check import GROUPS


def run(root, seed, mode):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    origin = PatchOrigin.learn(train, val, seed)
    model = EmbeddingExtent.learn(origin, train, val, seed, mode)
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
            rows[group + "/" + path.stem] = {
                k: count(m, truth) for k, m in model.masks(image).items() if m.any()
            }
    return {"limits": {k: v.tolist() for k, v in model.limits.items()}, "images": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
