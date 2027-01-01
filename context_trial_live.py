"""Recompute the selected checks on the full development split."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_trial import TrialReview
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    model = TrialReview.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    if model is None:
        return None
    print(root.name, model.choice, file=sys.stderr, flush=True)
    results = [{}, {}]
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        empty = np.zeros(im.shape[:2], bool)
        for i, rows in enumerate(results):
            mask = model.refine(im, empty, i)
            if mask.any():
                group = path.parent.name
                t = (
                    empty
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                rows[group + "/" + path.stem] = score(mask, t)
    return model.choice, results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")))
