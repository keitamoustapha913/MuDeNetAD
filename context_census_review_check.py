import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_census_review import inspect
from context_surplus_roles import RoleReview
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    valid = load_normals(root / "validation/good")
    review = RoleReview.learn(load_normals(root / "train/good"), valid)
    healthy = [inspect(review, im)[0] for im in valid]
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        values, masks = inspect(review, im)
        t = (
            np.zeros(im.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, im.shape[:2])
        )
        rows[key] = [values, {k: score(mask, t) for k, mask in masks.items()}]
    return [
        review.detector.limits["net"],
        review.centers.tolist(),
        review.spread.tolist(),
        healthy,
        rows,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))
