"""Evaluate localizing ambiguous inventory warnings on a single candidate."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_dense_mobile_report import evaluate
from .shared_dense_recount import corrections
from .shared_dense_slots import load_collections

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    cols = load_collections(roots)
    for root, train in zip(roots, cols, strict=True):
        for line in evaluate(root, cols, train, corrections):
            print(line, flush=True)
