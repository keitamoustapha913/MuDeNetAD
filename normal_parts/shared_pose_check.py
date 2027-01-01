"""Measure orientation and reconstruction options before combining with prior masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_pose import Memory
from .warning_cache import score


def measure(root, seed, aligned):
    train = load_normals(root / "train/good")
    model = Memory(train, aligned)
    model.train(seed)
    model.calibrate(load_normals(root / "validation/good"))
    rows = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        opts = dict(model.proposals(im))
        k = p.parent.name
        truth = (
            load_mask(root, k, p, im.shape[:2])
            if k != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[k + "/" + p.stem] = [
            int(truth.sum()),
            {
                key: [delta, *score(mask, truth)[1:]]
                for key, (delta, mask) in opts.items()
            },
        ]
    return root.name, seed, aligned, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            measure(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3]))),
            separators=(",", ":"),
        )
    )
