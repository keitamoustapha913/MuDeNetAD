"""Measure edge proposals on every image before replaying prior masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .edge_presence import EdgePresence
from .logical_scan_check import count
from .patch_origin import PatchOrigin
from .role_vacancy_check import GROUPS


def run(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    origin = PatchOrigin.learn(train, val, seed)
    model = EdgePresence.learn(origin, train, val, seed, controls=True)
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            proposals = model.masks(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                {k: count(m, truth) for k, m in proposals.items() if m.any()},
            ]
    return {"limits": model.limits.tolist(), "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
