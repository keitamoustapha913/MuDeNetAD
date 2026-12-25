"""Measure sensitivity of a contour decision to normal reference subsampling."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .closed_edges import EdgeMemory, observe
from .data import read
from .logical_scan_check import count


def check(root, path, seeds):
    def collect(split):
        return [
            observe(read(p))[1] for p in sorted((root / split / "good").glob("*.png"))
        ]

    train = collect("train")
    val = collect("validation")
    im = read(path)
    truth = load_mask(root, path.parent.name, path, im.shape[:2])
    report = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)

        def sample(rows, rng=rng):
            ids = rng.choice(len(rows), size=int(0.8 * len(rows)), replace=False)
            return np.vstack([rows[i] for i in sorted(ids)])

        model = EdgeMemory(sample(train), sample(val))
        mask = model.predict(im)
        report[seed] = count(np.zeros_like(truth) if mask is None else mask, truth)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.image, range(10)), allow_nan=False))
