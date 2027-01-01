import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_surplus_roles import RoleReview
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    model = RoleReview.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    if model is None:
        return None
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        choices = dict(model.options(im))
        if choices:
            t = (
                np.zeros(im.shape[:2], bool)
                if path.parent.name == "good"
                else load_mask(root, path.parent.name, path, im.shape[:2])
            )
            rows[key] = {k: score(mask, t) for k, mask in choices.items()}
    return [
        model.consistent,
        model.centers.tolist(),
        model.spread.tolist(),
        model.limit,
        rows,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))
