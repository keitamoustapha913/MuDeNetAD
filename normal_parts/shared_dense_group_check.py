"""Measure masked reconstruction on unseen healthy photos and grouping stability."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_dense_attention import regions
from .shared_dense_identity import grid
from .shared_dense_regions import partition as cluster
from .shared_dense_slots import fit, load_collections, partition, reconstruct


def agreement(a, b):
    """Adjusted Rand index, invariant to slot numbering."""
    table = np.bincount(
        (a.astype(np.int64) * (b.max() + 1) + b).ravel(),
        minlength=(a.max() + 1) * (b.max() + 1),
    ).reshape(a.max() + 1, b.max() + 1)

    def pairs(x):
        return float((x * (x - 1)).sum() / 2)

    left, right = pairs(table.sum(0)), pairs(table.sum(1))
    chance = left * right / (a.size * (a.size - 1) / 2)
    bound = (left + right) / 2
    return (pairs(table) - chance) / (bound - chance) if bound != chance else 1.0


def rmse(labels, valid):
    x = torch.from_numpy(valid.reshape(len(valid), -1, 3)).transpose(0, 1).flatten(1)
    p = torch.nn.functional.one_hot(torch.from_numpy(labels.ravel()).long()).float()
    mask = torch.from_numpy(np.indices(labels.shape).sum(0).ravel() % 2 == 0)
    error = 0.0
    for visible in (mask, ~mask):
        pred = reconstruct(p, x, visible)
        error += float((pred[~visible] - x[~visible]).square().sum())
    return 127.5 * np.sqrt(error / x.numel())


def check(roots, collections):
    seeds = (42, 7)
    shared = [fit(collections, s) for s in seeds]
    for index, (root, train) in enumerate(zip(roots, collections, strict=True)):
        valid = np.stack(
            [grid(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
        )
        fixed = np.zeros(train.shape[1:3], dtype="i")
        for label, area in enumerate(regions(*fixed.shape)):
            fixed[area] = label
        cases = {"grid": [fixed, fixed]}
        for mode in ("geometry", "appearance", "variation"):
            cases[mode] = [cluster(train, mode, s) for s in seeds]
        others = [v for j, v in enumerate(collections) if j != index]
        cases["random"] = [
            partition(fit(collections, s, steps=0), train) for s in seeds
        ]
        cases["shared"] = [partition(model, train) for model in shared]
        cases["excluded"] = [partition(fit(others, s), train) for s in seeds]
        for mode, (a, b) in cases.items():
            yield f"{root.name} {mode} groups {len(np.unique(a))} {len(np.unique(b))} rmse {rmse(a, valid):.3f} {rmse(b, valid):.3f} agreement {agreement(a, b):.4f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    for line in check(roots, load_collections(roots)):
        print(line, flush=True)
