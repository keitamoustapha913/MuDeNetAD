"""Recompute region-level transfers for all eligible material photographs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .materials import coverage_level
from .repeatable import Repeatable
from .shared_transfer import Transfer, active_region, masks
from .warning_cache import score


def run(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    model = Repeatable.learn(train, valid, seed)
    t = Transfer(model, train, valid, seed)
    level, _ = coverage_level(train)
    regions = masks(model, train.shape[1:3])
    rows = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        transfers = t.measure(im)
        visible = [active_region(im, m, level) for m in regions]
        group = p.parent.name
        truth = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[group + "/" + p.stem] = [
            transfers.tolist(),
            [score(v, truth) for v in regions],
            [score(v, truth) for v in visible],
        ]
    return root.name, seed, t.pairs, t.limit.tolist(), rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]), int(sys.argv[2])), separators=(",", ":")))
