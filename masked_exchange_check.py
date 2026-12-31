"""Check whether distant normal context predicts an entire learned group."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import cells
from masked_exchange import intervention, measurement
from masked_pool import MaskedPool
from normal_parts.data import read


def check(root):
    def load(split):
        return np.stack(
            [cells(read(p)) for p in sorted((root / split / "good").glob("*.png"))]
        )

    train = load("train")
    valid = load("validation")
    healthy = load("test")
    out = {}
    for seed in [42, 7]:
        model = MaskedPool.fit(train, seed)
        out[seed] = {
            margin: measurement(
                intervention(model, valid, margin), intervention(model, healthy, margin)
            )
            for margin in (0, 2)
        }
    return {"healthy": len(healthy), "trials": out}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
