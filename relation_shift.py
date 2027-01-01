"""Inspect high-scoring healthy regions and compare normal calibration splits."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import read
from texture_relation import neighborhoods, samples, scores, train


def peak(image, fitted):
    grid = neighborhoods(image)
    field = cv.GaussianBlur(scores(grid, fitted)["both"], (0, 0), 2 / 3)
    y, x = np.unravel_index(field.argmax(), field.shape)
    return [float(field[y, x]), int(y * 3 + 1), int(x * 3 + 1), grid[y, x].tolist()]


def inspect(root, fits):
    rows = {}
    for split in ("validation", "test", "train"):
        paths = sorted((root / split / "good").glob("*.png"))
        for path in paths:
            image = read(path)
            for seed, model in fits.items():
                rows.setdefault(seed, {}).setdefault(split, []).append(
                    peak(image, model)
                )
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:6]))
    rows = samples(roots, 42)
    fits = {s: train(rows, s) for s in (42, 7)}
    for index in map(int, sys.argv[6:]):
        root = roots[index]
        print(json.dumps([root.name, inspect(root, fits)], allow_nan=False), flush=True)
