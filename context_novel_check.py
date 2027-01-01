import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from context_novel import Novel
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    model = Novel.learn(load_normals(root / "train/good"))
    if model is None:
        return None
    valid = [model.locate(im) for im in load_normals(root / "validation/good")]
    peak = max(v for v, _, _ in valid)
    novel = max((v for v, _, d in valid if d > 1), default=peak)
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        v, mask, d = model.locate(im)
        if v <= novel:
            continue
        group = path.parent.name
        truth = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[group + "/" + path.stem] = [v, d, score(mask, truth)]
    return peak, novel, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")))
