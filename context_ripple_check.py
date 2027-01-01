import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_ripple import Ripple
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    model = Ripple.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    cal = model.cal
    paths = sorted((root / "test").glob("*/*.png"))
    out = {}
    for path in paths:
        im = read(path)
        key = path.parent.name + "/" + path.stem
        truth = (
            np.zeros(im.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, im.shape[:2])
        )
        for name, region in model.options(im):
            out.setdefault(name, {})[key] = score(region, truth)
    return len(paths), [a.tolist() for _, a in cal], out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))
