"""Refit the strip classifier and recount source overlaps."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_sweep import Sweep, prepare


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        prepared = prepare(train, val)
        print(root.name, prepared is not None, flush=True)
        data[root.name] = {}
        for seed in (42, 7, 17, 23):
            rows = None
            if prepared is not None:
                model = Sweep.learn(prepared, seed, learn_outline=False)
                rows = {"learned": {}}
                for path in sorted(root.glob("test/*/*.png")):
                    mask = model.predict(read(path))
                    if mask.any():
                        rows["learned"].update(recount([path], root, [mask]))
                print(seed, model.limit, rows, flush=True)
            data[root.name][str(seed)] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_sweep"):
        raise ValueError("Different extension counts")
