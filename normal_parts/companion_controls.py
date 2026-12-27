"""Compare true and scrambled reference spots on simulated validation examples."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .companion import diagnostic, fit, pairs
from .data import load_normals


def run(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    a, b, y = pairs(val, 173, 1400)
    shuffled = np.random.default_rng(42).permutation(a)
    for seed in [42, 7, 13, 31]:
        data = pairs(train, seed, 5500)
        for mode in ("solo", "paired"):
            model = fit(data, seed, mode)
            print(
                seed,
                mode,
                diagnostic(model, (a, b, y), mode),
                diagnostic(model, (shuffled, b, y), mode),
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
