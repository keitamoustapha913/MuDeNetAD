"""Refit both dark spot classifiers and compare their pixel counts."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_pit import Pits, SpotReview, landmarks


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        model = landmarks(train, val)
        print(root.name, model is not None, flush=True)
        data[root.name] = None
        if model is None:
            continue
        data[root.name] = {}
        limit = SpotReview.calibrate(model, train, val)
        for seed in (42, 7):
            review = SpotReview(Pits.train_on(model, train, val, seed), limit)
            rows = {
                tag: {}
                for tag in ("random", "focused", "both", "unguarded", "pair", "review")
            }
            for path in sorted(root.glob("test/*/*.png")):
                for tag, mask in review.options(read(path)).items():
                    if mask.any():
                        rows[tag].update(recount([path], root, [mask]))
            print(seed, rows, flush=True)
            data[root.name][str(seed)] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_pit_review"):
        raise ValueError("Different spot predictions")
