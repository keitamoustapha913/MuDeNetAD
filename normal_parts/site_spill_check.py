"""Refit both classifiers and recount all nonempty spill outlines."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_spill import learn


def evaluate(root, seeds=(42, 7)):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    predict = learn(train, val, seeds)
    if predict is None:
        return None
    rows = {"either": {}, "consensus": {}}
    for path in sorted(root.glob("test/*/*.png")):
        for mode, mask in predict(read(path)).items():
            if mask is not None and mask.any():
                rows[mode].update(recount([path], root, [mask]))
    return rows


def alternate(root):
    from .site_crowd import Crowd

    records = evaluate(root, (13, 31))
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    radii = {str(s): Crowd.learn(train, val, s).radius for s in (42, 7)}
    return [radii, records["consensus"]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for arg in sys.argv[1:]:
        root = Path(arg)
        result = evaluate(root)
        if result != archive("site_spill")[root.name]:
            raise ValueError("Different patch predictions")
        if (
            result is not None
            and alternate(root) != archive("site_spill_extra")[root.name]
        ):
            raise ValueError("Different component radius or alternate start proposals")
        print(root.name, "verified", result is not None, flush=True)
