"""Fit shared center-context classifiers, then check every empty prediction."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from texture_candidates_check import evaluate
from texture_relation import candidates, samples, train
from tile_reliability_check import empty

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if len({r.resolve() for r in roots}) != 5 or len(roots) != 5:
        raise ValueError("Expected five collections")
    rows = samples(roots, 42)
    fits = {s: train(rows, s) for s in (42, 7)}
    eligible = empty()
    for root in roots:
        print(
            json.dumps(evaluate(root, eligible, fits, candidates), allow_nan=False),
            flush=True,
        )
