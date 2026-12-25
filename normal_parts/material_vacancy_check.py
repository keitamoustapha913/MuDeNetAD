"""Refit normal material inventory to isolate its missing-object check."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .origin_inventory import OriginInventory
from .shared_composition import vacancy_mask


def run(root, seed):
    model, _ = OriginInventory.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model is None:
        raise ValueError("Material model unavailable")
    images = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask = vacancy_mask(model, image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = (
                [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())]
                if mask is not None
                else [int(truth.sum()), 0, 0]
            )
    return images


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
