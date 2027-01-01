"""Refit both inspectors and count the effects of alternate arbitration rules."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cell_review import ReviewedCells
from context_cells_check import annotations
from context_palette import PaletteFallback
from context_palette_merge import ColorSupport, refine
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, seed):
    train, valid = [
        np.stack([read(p, 320) for p in sorted((root / group / "good").glob("*.png"))])
        for group in ("train", "validation")
    ]
    model = ReviewedCells(train, valid, seed)
    review = ColorSupport(train, valid, seed)
    fallback = PaletteFallback(model, review)
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    base = {}
    changes = {}
    for path in paths:
        x = read(path, 320)
        mask = fallback.predict(x, shape)
        maps = review.outlines(x, shape)
        key = path.parent.name + "/" + path.stem
        if maps[0].any():
            original = model.predict(x, shape)
            variants = [
                refine(original, color, rule)
                for color in maps
                for rule in ("empty", "smaller", "color")
            ]
            if not np.array_equal(mask, variants[0]):
                raise ValueError("Different fallback")
        truth = annotations(root, [path])[0]
        base[key] = score(mask, truth)
        if maps[0].any():
            changes[key] = [score(v, truth) for v in variants]
    return [root.name, seed, base, changes]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), int(sys.argv[2])), allow_nan=False))
