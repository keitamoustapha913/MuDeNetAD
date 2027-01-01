import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_modes import prepare
from moving_modes_filter import MobileReview
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    data = prepare(load_normals(root / "train/good"))
    if data is None:
        return None
    models = {s: MobileReview(data, s) for s in (42, 7)}
    result = {}
    for split in ("validation", "test"):
        for path in sorted((root / split).glob("*/*.png")):
            image = read(path)
            masks = {
                k + str(s): m
                for s, model in models.items()
                for k, m in model.options(image).items()
                if m.any()
            }
            group = path.parent.name
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            result[split + "/" + group + "/" + path.stem] = {
                k: score(m, truth) for k, m in masks.items()
            }
    return [root.name, models[42].limits.tolist(), result]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")))
