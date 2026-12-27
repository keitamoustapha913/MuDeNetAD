"""Refit normal component classes for each collection and recount projections."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_panel import Panel


def evaluate(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    review = Panel.learn(train, val)
    if review is None:
        return None
    limits = {s: (v + review.movement).tolist() for s, v in review.limits.items()}
    if limits != archive("site_panel_limits")[root.name]:
        raise ValueError("Different motion limits")
    rows = {s: {key: {} for key in review.padding} for s in review.models}
    for p in sorted(root.glob("test/*/*.png")):
        for (s, key), mask in review.options(read(p)).items():
            rows[s][key].update(recount([p], root, [mask]))
    return [review.centers.tolist(), rows]


def collect(roots):
    result = {}
    for root in roots:
        r = evaluate(root)
        print(
            root.name,
            r and (r[0], {s: len(v["95"]) for s, v in r[1].items()}),
            flush=True,
        )
        result[root.name] = r
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_panel"):
        raise ValueError("Different component regions or proposals")
