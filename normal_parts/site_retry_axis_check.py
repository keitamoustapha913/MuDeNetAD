"""Refit normal landmark and endpoint models on the selected mobile collection."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .mobile_extent import MobileExtent
from .site_bruise_check import recount
from .site_retry_axis import review
from .site_stem import Stem


def evaluate(root, stem):
    rows = {"retry": {}, "short": {}}
    for p in sorted(root.glob("test/*/*.png")):
        proposal = review(stem, read(p))
        if proposal is not None:
            mode, mask = proposal
            rows[mode].update(recount([p], root, [mask]))
    return rows


def fit(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    stem = Stem.learn(MobileExtent.learn(train, val, seed), train)
    return evaluate(root, stem)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    for seed in sys.argv[2:] or ("42", "7"):
        if fit(root, int(seed)) != archive("site_retry_axis_v2")[seed][root.name]:
            raise ValueError("Different mobile proposals")
        print(root.name, seed, "verified", flush=True)
