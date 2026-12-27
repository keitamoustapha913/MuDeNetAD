"""Refit the center and appearance models before comparing pixel counts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_crowd import Crowd


def evaluate(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = Crowd.learn(train, val, seed)
    if model is None:
        return None
    rows = {"count": {}, "verified": {}}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        points = np.column_stack(model.detector.locate(im))
        for label, mask in model.options(im, points).items():
            rows[label].update(recount([path], root, [mask]))
    return [int(model.part.sum()), rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    for arg in sys.argv[2:]:
        root = Path(arg)
        result = evaluate(root, seed)
        if result != archive("site_crowd")[str(seed)][root.name]:
            raise ValueError("Different component predictions")
        print(root.name, seed, "verified", result is not None, flush=True)
