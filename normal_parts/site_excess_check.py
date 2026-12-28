"""Regenerate landmark reach proposals before scoring."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_excess import Excess


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        data[root.name] = {}
        for seed in (42, 7):
            print(root.name, seed, flush=True)
            model = Excess.learn(train, val, seed)
            record = None
            if model is not None:
                record = {tag: {} for tag in model.cuts}
                for path in sorted(root.glob("test/*/*.png")):
                    for label, mask in model.options(read(path)).items():
                        record[label].update(recount([path], root, [mask]))
                print(model.cuts, model.maxima, record, flush=True)
            data[root.name][str(seed)] = record
        del train, val
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_excess"):
        raise ValueError("Different excess predictions")
