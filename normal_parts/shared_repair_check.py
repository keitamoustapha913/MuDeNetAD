"""Record intervention outcomes using only healthy donors."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_repair import Repair
from .warning_cache import score


def run(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    model = Repair.learn(train, valid, seed)
    if model is None:
        return root.name, seed, None
    rows = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        prior = model.model.predict(im)
        opts, stats = model.options(im, prior)
        opts["prior"] = prior
        group = p.parent.name
        truth = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[group + "/" + p.stem] = [
            int(truth.sum()),
            stats,
            {k: score(v, truth)[1:] for k, v in opts.items()},
        ]
    return root.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in map(Path, sys.argv[2:]):
        print(json.dumps(run(p, int(sys.argv[1])), separators=(",", ":")), flush=True)
