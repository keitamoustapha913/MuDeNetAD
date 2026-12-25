"""Fit normal patch regions independently of the archived landmark predictions."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .adaptive_origin import AdaptiveOrigin
from .data import load_normals, read


def run(root, seed):
    model, result = AdaptiveOrigin.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model is None:
        return result
    images = {}
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            masks = model.masks(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                {k: [int((m & truth).sum()), int(m.sum())] for k, m in masks.items()},
            ]
    return result | {"images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[2])
    print(
        json.dumps(
            {root.name: run(root, int(sys.argv[1]))},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
