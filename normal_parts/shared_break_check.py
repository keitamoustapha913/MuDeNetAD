"""Evaluate neural restoration of partial objects on healthy and defective arrays."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_break import BreakReview
from .shared_cells import discover
from .warning_cache import score


def run(root, seed):
    train = load_normals(root / "train/good")
    axes = discover(train)
    if axes is None:
        return root.name, seed, None
    model = BreakReview(axes, train, load_normals(root / "validation/good"), seed)
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        proposals = model.options(im)
        g = path.parent.name
        truth = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[g + "/" + path.stem] = [
            int(truth.sum()),
            {k: score(v, truth)[1:] for k, v in proposals.items()},
        ]
    return root.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in map(Path, sys.argv[2:]):
        print(json.dumps(run(p, int(sys.argv[1])), separators=(",", ":")), flush=True)
