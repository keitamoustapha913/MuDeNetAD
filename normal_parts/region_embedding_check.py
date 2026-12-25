"""Compare local embedding distances and mean patch distances at three scales."""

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
from .region_embedding import RegionEmbedding, segment
from .role_vacancy_check import GROUPS


def run(root, seed, mode):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    origin = PatchOrigin.learn(train, val, seed)
    model = RegionEmbedding.learn(origin, train, val, seed, mode)
    if model is None:
        return None
    rows = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            z = model.score(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            counts = {}
            for i, field in enumerate(z.transpose(2, 0, 1)):
                if field.max() <= 1:
                    continue
                for r in (0.55, 0.75, 0.9):
                    counts[f"{i}_{r}"] = count(segment(field, truth.shape, r), truth)
            rows[group + "/" + path.stem] = [z.max((0, 1)).tolist(), counts]
    return {"limits": model.limits.tolist(), "images": rows}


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
