"""Refit support models and verify predicted areas against the source masks."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_tab import Tab


def evaluate(model, root):
    rows = {tag: {} for tag in ("all", "stable", "network", "combined")}
    for path in sorted(root.glob("test/*/*.png")):
        for tag, mask in model.options(read(path)).items():
            if mask.any():
                rows[tag].update(recount([path], root, [mask]))
    return rows


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        data[root.name] = {}
        for seed in (42, 7):
            model = Tab.learn(train, val, seed)
            print(root.name, seed, model.limits if model else None, flush=True)
            rows = None if model is None else evaluate(model, root)
            if rows:
                print(rows["combined"], flush=True)
            data[root.name][str(seed)] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_tab"):
        raise ValueError("Different support counts")
