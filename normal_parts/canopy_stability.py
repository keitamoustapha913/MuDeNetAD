"""Rebuild the same normal features and compare same-seed fits exactly."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .canopy import bank, train
from .data import read


def repeat(paths, stable, seed=42):
    def fit_once():
        rows, loc = bank((read(p) for p in paths), stable=stable)
        net = train(rows, seed, True)[0][0]
        weights = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
        return rows, loc, weights

    a = fit_once()
    b = fit_once()
    for name, x, y in zip(("training", "reference", "weights"), a, b, strict=True):
        print(
            name,
            "different values",
            np.count_nonzero(x != y),
            "maximum difference",
            np.max(abs(x - y)),
        )
        if stable:
            np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    repeat(
        sorted(Path(sys.argv[1]).glob("train/good/*.png"))[::4],
        "--original" not in sys.argv,
    )
