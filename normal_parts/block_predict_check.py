"""Compare normal covariance groups and equally sized shuffled groups."""

import json
import lzma
import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import torch

from .bag_repair_check import run
from .block_predict import prepare

MODES = {
    "position": [0],
    "tile": [1],
    "random": [2],
    "learned": [3],
    "all": [0, 1, 2, 3],
}

if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    balanced = sys.argv[1:2] == ["--balanced"]
    paths = sys.argv[2:] if balanced else sys.argv[1:]
    name = "block_split" if balanced else "block_predict"
    results = run(
        list(map(Path, paths)),
        partial(prepare, balanced=balanced),
        MODES,
        ("position", "tile", "random", "learned"),
    )
    with lzma.open(f"normal_parts_{name}.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
