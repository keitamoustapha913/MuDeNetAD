"""Refit the blend inspector and check every eligible prediction."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_blend_report import read, review
from .shared_origin_live import verify

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = {p.name: p for p in map(Path, sys.argv[2:])}
    base, cases = read(seed)
    revised = review(base, cases, "joint5", "rough", "empty")
    for p, r in cases.items():
        if r is not None:
            print(p, seed, verify(roots[p], seed, revised[p], blend_material=True))
