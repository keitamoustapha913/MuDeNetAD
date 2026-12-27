"""Refit landmarks and both sets of four surface predictors, then recount masks."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_zone import Zone


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        review = Zone.learn(train, val, controls=True)
        print(root.name, review is not None, flush=True)
        data[root.name] = None
        if review is not None:
            print(review.cuts, flush=True)
            rows = {k: {} for k in review.methods()}
            for p in sorted(root.glob("test/*/*.png")):
                for tag, mask in review.options(read(p)).items():
                    rows[tag].update(recount([p], root, [mask]))
            data[root.name] = rows
            print({k: len(v) for k, v in rows.items()}, flush=True)
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_zone"):
        raise ValueError("Different zone predictions")
