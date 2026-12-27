"""Refit normal width profiles and compare all proposed masks to archived counts."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_double import WidthReview


def evaluate(root, train, val, seed):
    review = WidthReview.learn(train, val, seed)
    if review is None:
        return None
    rows = {"width": {}, "confirmed": {}}
    for path in sorted(root.glob("test/*/*.png")):
        for mode, mask in review.options(read(path)).items():
            rows[mode].update(recount([path], root, [mask]))
    return [review.limit.tolist(), rows]


def collect(roots):
    result = {"42": {}, "7": {}}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for s, d in result.items():
            r = evaluate(root, train, val, int(s))
            print(root.name, s, r and r[1], flush=True)
            d[root.name] = r
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_double"):
        raise ValueError("Different width profiles or proposals")
