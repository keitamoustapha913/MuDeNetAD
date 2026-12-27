"""Check the next-ranked surface with an independent normal compatibility fit."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .cohort_check import evaluate
from .data import read
from .habitat import descriptor, fit, focus, sample, summarize
from .rupture_check import PAIRS


def next_group(images):
    grid = [descriptor(im) for im in images]
    labels, mean, sd = summarize(grid)
    _, weights = focus(labels, mean, sd)
    if len(weights) < 2:
        return None
    sub = labels == np.argsort(-weights, kind="stable")[1]
    return sample(grid, sub), sub


def run(root, folder):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
    found = next_group(images)
    if found is None:
        return
    bank, sub = found
    print(root.name, sub.sum(), flush=True)
    nets = {(seed, "second"): fit(bank, seeds, 16) for seed, seeds in PAIRS.items()}
    evaluate(root, folder, sub, nets)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for path in sys.argv[2:]:
        run(Path(path), Path(sys.argv[1]))
