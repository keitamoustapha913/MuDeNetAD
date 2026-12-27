"""Independently refit the surface stage and recount intersections."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_fleck import learn

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    paths = sorted(root.glob("test/*/*.png"))
    inspect = learn(train, val, seed)
    photos = [read(p) for p in paths]
    rows = recount(paths, root, inspect(photos))
    if rows != archive("site_fleck")[root.name][str(seed)]["hidden"]:
        raise ValueError("Different hidden responses")
    print(root.name, seed, "verified")
