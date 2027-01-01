"""Measure learned scale response before and after local calibration."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_density import Density
from .warning_cache import score


def run(root, seed):
    detector = Density(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    rows = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        opts = dict(detector.options(im))
        k = p.parent.name
        truth = (
            load_mask(root, k, p, im.shape[:2])
            if k != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[k + "/" + p.stem] = [
            int(truth.sum()),
            {
                key: [round(delta, 4), *score(mask, truth)[1:]]
                for key, (delta, mask) in opts.items()
            },
        ]
    return root.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]), int(sys.argv[2])), separators=(",", ":")))
