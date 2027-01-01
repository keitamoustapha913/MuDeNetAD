import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_reach import Reach
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    model = Reach.learn(load_normals(root / "train/good"))
    if model is None:
        return None
    model.calibrate(load_normals(root / "validation/good"))
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        v, mask, d = model.model.locate(im)
        if v <= model.limit:
            continue
        group = path.parent.name
        t = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        y, x = np.where(mask)
        rows[group + "/" + path.stem] = [
            v,
            d,
            model.distance(mask),
            x.mean(),
            y.mean(),
            score(mask, t),
        ]
    return model.limit, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")))
