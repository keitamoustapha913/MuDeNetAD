"""Check whether distant parts predict one another on unlabelled normal images."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .reciprocal import describe, downsample, regions, skill


def check(grid, label):
    held = np.arange(len(grid)) % 5 == 0
    pair = regions(grid[~held])
    if pair is None:
        print(label, "no candidate")
        return None
    parts, axis = pair
    a = describe(grid, parts)
    x, y = a[~held], a[held]
    pooled = x.reshape(-1, x.shape[-1])
    center, scale = pooled.mean(0), pooled.std(0).clip(1)
    u, v = (x - center) / scale, (y - center) / scale
    w = np.linalg.lstsq(u.reshape(-1, 6), u[:, ::-1].reshape(-1, 6), rcond=None)[0]
    base = ((u.mean(0) - v) ** 2).mean((0, 2))[::-1]
    linear = 1 - ((v @ w - v[:, ::-1]) ** 2).mean((0, 2)) / base.clip(1e-12)
    print(
        label,
        "axis",
        axis,
        "linear",
        linear,
        "neural",
        [skill(x, y, s) for s in (42, 7, 13)],
        flush=True,
    )
    return axis


def run(train):
    grid = downsample(train)
    axis = check(grid, "original")
    check(np.rot90(grid, axes=(1, 2)), "rotated")
    if axis is None:
        return
    oriented = grid.swapaxes(1, 2) if axis else grid
    middle = oriented.shape[2] // 2
    for offset in (1, 2, 3, 7, 11, 17, 29, 53, 71, 101):
        swapped = oriented.copy()
        swapped[:, :, middle:] = np.roll(oriented[:, :, middle:], offset, axis=0)
        check(swapped, ("shift", offset))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(root.name)
        run(load_normals(root / "train/good"))
