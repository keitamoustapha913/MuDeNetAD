"""Fit the context model within the most variable low-texture surface."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import habitat as h
from .data import read
from .rind_check import evaluate
from .rupture_check import PAIRS, save


def run(root, folder):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
    rows, sub, weights, sizes = h.focused_examples(train)
    mask = np.ones(train[0].shape[:2], bool)
    del train
    inputs = {
        p: h.descriptor(read(p))
        for p in sorted(
            list(root.glob("validation/good/*.png")) + list(root.glob("test/*/*.png"))
        )
    }
    for seed in PAIRS:
        record = evaluate(root, 16, seed, rows, sub, mask, inputs)
        record["weights"] = weights.tolist()
        record["sizes"] = sizes.tolist()
        save(folder, root.name, seed, "focus", record)
        print(root, seed, np.max(record["cal"], 0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(*map(Path, sys.argv[1:3]))
