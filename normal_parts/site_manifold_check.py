"""Refit normal surface descriptors and recount every proposed region."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_manifold import POLICIES, SurfaceReview


def evaluate(root, review):
    if review is None:
        return None
    rows = {key: {} for key in POLICIES}
    for path in sorted(root.glob("test/*/*.png")):
        for mode, mask in review.options(read(path)).items():
            rows[mode].update(recount([path], root, [mask]))
    return rows


def collect(roots, seed):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        review = SurfaceReview.learn(train, val, seed)
        data[root.name] = evaluate(root, review)
        print(root.name, seed, review and review.limits, flush=True)
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    if collect(map(Path, sys.argv[2:]), seed) != archive("site_manifold")[str(seed)]:
        raise ValueError("Different normal surface proposals")
