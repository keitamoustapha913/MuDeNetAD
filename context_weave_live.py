import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_weave import WeaveReview
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root, seeds):
    model = WeaveReview.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seeds
    )
    rows = {}
    paths = sorted((root / "test").glob("*/*.png"))
    for p in paths:
        im = read(p)
        masks = model.propose(im)
        if masks:
            m = (
                np.zeros(im.shape[:2], bool)
                if p.parent.name == "good"
                else load_mask(root, p.parent.name, p, im.shape[:2])
            )
            rows[p.parent.name + "/" + p.stem] = {
                k: score(v, m) for k, v in masks.items()
            }
    return len(paths), rows


SEEDS = {"live": (42, 7), "alternate": (13, 29), "repeat": (3, 19), "other": (11, 23)}

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), SEEDS[sys.argv[2]]),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
