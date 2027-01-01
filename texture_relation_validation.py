"""Measure preference for intact neighborhoods on held-out good photos."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import read
from texture_relation import exchange, neighborhoods, samples, scores, train


def compare(rows, model):
    original = scores(rows, model)
    altered = scores(exchange(torch.from_numpy(rows)), model)
    return {
        name: float(
            np.mean(
                (altered[name] > value).astype(float) + 0.5 * (altered[name] == value)
            )
        )
        for name, value in original.items()
    }


def validation(root):
    rng = np.random.default_rng(99)
    rows = []
    for path in sorted((root / "validation/good").glob("*.png")):
        grid = neighborhoods(read(path)).reshape(-1, 3, 6)
        rows.append(grid[rng.integers(len(grid), size=512)])
    return np.stack(rows)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if len({r.resolve() for r in roots}) != 5 or len(roots) != 5:
        raise ValueError("Expected five collections")
    rows = samples(roots, 42)
    fits = {s: train(rows, s) for s in (42, 7)}
    for root in roots:
        good = validation(root)
        print(
            json.dumps(
                [
                    root.name,
                    len(good),
                    {s: compare(good, model) for s, model in fits.items()},
                ],
                allow_nan=False,
            ),
            flush=True,
        )
