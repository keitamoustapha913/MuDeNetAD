import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_surplus import Surplus
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    model = Surplus.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    if model is None:
        return root.name, None
    rows = {key + suffix: {} for key in model.limits for suffix in ("", "_bright")}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        for name, mask in model.options(im):
            t = (
                np.zeros(mask.shape, bool)
                if path.parent.name == "good"
                else load_mask(root, path.parent.name, path, mask.shape)
            )
            rows[name][key] = score(mask, t)
    return root.name, [model.count, model.sizes, model.limits, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))
