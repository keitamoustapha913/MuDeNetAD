import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_weave import Weave
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root, width):
    model = Weave.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), width
    )
    rows = {}
    paths = sorted((root / "test").glob("*/*.png"))
    for p in paths:
        im = read(p)
        ratios, masks = model.options(im)
        if masks:
            m = (
                np.zeros(im.shape[:2], bool)
                if p.parent.name == "good"
                else load_mask(root, p.parent.name, p, im.shape[:2])
            )
            rows[p.parent.name + "/" + p.stem] = [
                ratios.tolist(),
                {k: score(v, m) for k, v in masks.items()},
            ]
    return len(paths), model.limits.tolist(), model.floors.tolist(), rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), int(sys.argv[2])),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
