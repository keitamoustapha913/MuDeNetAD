"""Refit the elongated inventory inspector from healthy photos."""

import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import torch

from .shared_dense_corruption import study
from .shared_dense_cutout import refine
from .shared_dense_mobile_report import evaluate
from .shared_dense_slots import load_collections
from .shared_dense_spans import evaluate_spans

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    cols = load_collections(roots)
    for root, train_grid in zip(roots, cols, strict=True):
        extra = sorted(root.glob("train/good/*.png"))[len(train_grid) :]
        for line in evaluate(
            root,
            cols,
            train_grid,
            partial(study, extra=extra, refine=refine),
            seeds=(seed,),
            extension=evaluate_spans,
        ):
            print(line, flush=True)
