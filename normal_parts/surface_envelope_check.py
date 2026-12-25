"""Fit from photographs and count pixels on all three evaluation splits."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .surface_envelope import SurfaceEnvelope


def run(root, seed):
    model = SurfaceEnvelope.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    print(root.name, seed, model.limits, file=sys.stderr, flush=True)
    images = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            masks = model.masks(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                {
                    k: [int((mask & truth).sum()), int(mask.sum())]
                    for k, mask in masks.items()
                    if mask.any()
                },
            ]
    return {"limits": model.limits, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(Path(sys.argv[2]), int(sys.argv[1])),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
