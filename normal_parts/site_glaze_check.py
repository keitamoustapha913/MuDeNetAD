"""Refit from normal photos and check all predicted intersections."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_glaze import learn


def evaluate(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    inspect = learn(train, val, seed)
    paths = sorted(root.glob("test/*/*.png"))
    return recount(paths, root, (inspect(read(p)) for p in paths))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    for seed, rows in archive("site_glaze")[root.name].items():
        if evaluate(root, int(seed)) != rows:
            raise ValueError("Different highlight masks or counts")
        print(root.name, seed, "verified", flush=True)
