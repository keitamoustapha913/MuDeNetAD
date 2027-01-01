"""Measure simulated outline correction on five healthy validation sets."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .shared_outline import fit, multiscale, recentered, samples, validation


def mixed_train(paths):
    regions = []
    for p in paths:
        items = list(
            multiscale(read(q) for q in sorted((p / "train/good").glob("*.png"))[::5])
        )
        print("training", p.name, len(items), file=sys.stderr)
        if items:
            regions.extend(
                items[i] for i in np.linspace(0, len(items) - 1, 250, dtype=int)
            )
    return regions


def transfer(root, others, seed):
    bank = list(samples(load_normals(root / "train/good")[::2]))
    val = list(samples(load_normals(root / "validation/good")))
    model = fit(bank, seed)
    print(seed, len(bank), validation(val, model), recentered(val, model), flush=True)
    model = fit(bank, seed, recrop=True)
    for path in [root, *others]:
        images = load_normals(path / "validation/good")
        for extract in (samples, multiscale):
            parts = list(extract(images))
            print(
                seed,
                path.name,
                extract.__name__,
                len(parts),
                recentered(parts, model) if parts else None,
                flush=True,
            )

    joint = fit(mixed_train([*others[:2], root, *others[2:]]), seed, recrop=True)
    for path in [root, *others]:
        parts = list(multiscale(load_normals(path / "validation/good")))
        print(
            seed,
            path.name,
            "mixed",
            len(parts),
            recentered(parts, joint) if parts else None,
            flush=True,
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, *others = map(Path, sys.argv[2:])
    transfer(root, others, int(sys.argv[1]))
