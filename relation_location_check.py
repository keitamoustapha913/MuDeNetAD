"""Test normal response calibration without product-specific exclusion zones."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from relation_location import candidates, fit
from relation_mining_check import compare
from texture_relation import samples, train

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if len(roots) != 5 or len({r.resolve() for r in roots}) != 5:
        raise ValueError("Expected five collections")
    rows = samples(roots, 42)
    fits = {s: train(rows, s) for s in (42, 7)}
    compact = {
        s: (center, scale, {"both": models["both"]})
        for s, (center, scale, models) in fits.items()
    }
    compare(roots, compact, candidates, lambda root: (compact, fit(root, compact)))
