"""Measure how often the full veto erases a known bright insert."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .gloss import Gloss


def controls(val, seed):
    rng = np.random.default_rng(seed)
    for im in val:
        side = min(im.shape[:2])
        y, x = rng.integers(side // 5, np.array(im.shape[:2]) - side // 5)
        mask = np.zeros(im.shape[:2], np.uint8)
        axes = tuple(map(int, rng.integers(side // 25, side // 10, 2)))
        cv.ellipse(
            mask, (int(x), int(y)), axes, float(rng.uniform(0, 180)), 0, 360, 1, -1
        )
        level = rng.uniform(130, 210)
        for width in (1, 4, 8):
            alpha = cv.GaussianBlur(mask.astype("f"), (0, 0), width)[..., None]
            mixed = im * (1 - alpha) + level * alpha
            yield width, np.uint8(mixed), mask.astype(bool)


def check(model, val, seed):
    counts = {}
    for width, im, mask in controls(val, seed):
        counts.setdefault(width, []).append(not model.predict(im, mask).any())
    return {width: (sum(v), len(v)) for width, v in counts.items()}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    val = load_normals(root / "validation/good")
    train = load_normals(root / "train/good")
    for s in (42, 1042):
        model = Gloss.learn(train, val, s)
        print(s, check(model, val, 13), flush=True)
