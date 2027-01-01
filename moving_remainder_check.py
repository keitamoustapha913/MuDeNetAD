"""Measure complementary evidence for mobile parts beyond compact matches."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_remainder import fields, signals
from normal_parts.data import load_normals, read
from normal_parts.motif_space import MotifSpace
from normal_parts.patch_search import PatchSearch
from normal_parts.warning_cache import score


def evaluate(root, paths, space, grids, samples):
    keys = [p.parent.name + "/" + p.stem for p in paths]
    runs = {}
    for seed in (42, 7):
        result = signals(grids, samples, space, space.search.outer, seed)
        if result is None:
            return None
        count, outputs = result
        runs[str(seed)] = {
            name: [
                float(a.min()),
                [key for key, flag in zip(keys, b < a.min(), strict=True) if flag],
            ]
            for name, (a, b) in outputs.items()
        }
    table = {}
    for key, p, (free, _) in zip(keys, paths, samples[-1], strict=True):
        truth = (
            load_mask(root, p.parent.name, p, free.shape)
            if p.parent.name != "good"
            else np.zeros_like(free)
        )
        table[key] = [score(mask, truth) for mask in (space.area, free)]
    return [count, runs, table]


def check(root):
    train = load_normals(root / "train/good")
    search = PatchSearch.learn(train)
    if search is None:
        return None
    space = MotifSpace(search, train)
    paths = sorted((root / "test").glob("*/*.png"))
    images = [train, load_normals(root / "validation/good"), [read(p) for p in paths]]
    samples = [[space.extract(im) for im in ims] for ims in images]
    return evaluate(root, paths, space, [fields(ims) for ims in images], samples)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
