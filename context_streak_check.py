import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_streak import Streak
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, model_type=Streak):
    def photos(folder):
        return (read(p) for p in sorted((root / folder / "good").glob("*.png")))

    model = model_type.learn(photos("train"), photos("validation"))
    if model is None:
        return root.name, None
    rows = {key: {} for key in model.limits}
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
    return root.name, [model.limits, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    from context_streak_live import Rendered, Spatial

    print(
        json.dumps(
            check(
                Path(sys.argv[1]),
                Spatial
                if "--spatial" in sys.argv
                else Rendered
                if "--render" in sys.argv
                else Streak,
            ),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
