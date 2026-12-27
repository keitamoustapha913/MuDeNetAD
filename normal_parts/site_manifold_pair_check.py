"""Verify the healthy-only landmark choice and two additional surface starts."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .extent_mass_results import read
from .site_crowd import Crowd
from .site_manifold import SurfaceReview, choose
from .site_manifold_check import evaluate


def record(root, models, train, val):
    best, gaps = choose(models, val)
    if best is None:
        return None, None
    rows = {
        str(s): evaluate(root, SurfaceReview.fit(models[best], train, val, s))
        for s in (42, 7, 13, 31)
    }
    primary = [
        best,
        {str(s): v for s, v in gaps.items()},
        {s: rows[s] for s in ("42", "7")},
    ]
    return primary, {s: rows[s] for s in ("13", "31")}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    primary = read("site_manifold_pair")
    other = read("site_manifold_other")
    for root in map(Path, sys.argv[1:]):
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
        if record(root, models, train, val) != (
            primary.get(root.name),
            other.get(root.name),
        ):
            raise ValueError("Different landmark choice or surface counts")
        print(root.name, "verified", flush=True)
