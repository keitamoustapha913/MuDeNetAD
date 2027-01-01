"""Refit inventory checks on healthy images and evaluate proposals before any prior."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_mixture import InventoryCheck
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root, seeds=(42, 7)):
    model = InventoryCheck.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seeds=seeds,
    )
    if model is None:
        return None
    paths = sorted((root / "test").glob("*/*.png"))
    rows = {}
    for path in paths:
        im = read(path)
        proposal = model.propose(im)
        if proposal is not None:
            mix, shortage, mask = proposal
            truth = (
                np.zeros(mask.shape, bool)
                if path.parent.name == "good"
                else load_mask(root, path.parent.name, path, mask.shape)
            )
            rows[path.parent.name + "/" + path.stem] = [
                mix,
                shortage,
                score(mask, truth),
            ]
    return len(paths), rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(
                Path(sys.argv[1]), (13, 29) if "--alternate" in sys.argv else (42, 7)
            ),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
