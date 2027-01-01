"""Recheck the learned surface on other initializations with the same empty photos."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from curved_consensus import combine, eligible
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.site_curved import Curved
from normal_parts.site_exposure import discover, downsample, fit
from normal_parts.warning_cache import score


def check(root, seeds):
    import numpy as np

    train, valid = (
        load_normals(root / split / "good") for split in ("train", "validation")
    )
    small = downsample(train)
    models = [
        Curved.learn(discover(fit(small, s), train), train, valid, s) for s in seeds
    ]
    keys = eligible(root.name)
    rows = {}
    for key in keys:
        path = root / "test" / (key + ".png")
        image = read(path)
        blank = np.zeros(image.shape[:2], bool)
        masks = [
            m.options(image, blank)[-1] if m is not None else blank for m in models
        ]
        if any(m.any() for m in masks):
            union = combine(*masks)["agreement"]
            truth = (
                load_mask(root, path.parent.name, path, blank.shape)
                if path.parent.name != "good"
                else blank
            )
            rows[key] = [score(m, truth) for m in (*masks, union)]
    return [root.name, seeds, [m is not None for m in models], len(keys), rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), (13, 29)), allow_nan=False))
