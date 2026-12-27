"""Refit component detectors and every surround predictor on healthy photos."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_manifold import Crowd, choose
from .site_surround import Surround


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
        best, _ = choose(models, val)
        print(root.name, best, flush=True)
        data[root.name] = None
        if best is None:
            continue
        model = Surround.fit(models[best], train, val)
        rows = {
            tag + suffix: {} for tag in model.predictors for suffix in ("", "_open")
        }
        for p in sorted(root.glob("test/*/*.png")):
            for tag, mask in model.options(read(p)).items():
                rows[tag].update(recount([p], root, [mask]))
        print({k: len(v) for k, v in rows.items()}, flush=True)
        data[root.name] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_surround"):
        raise ValueError("Different surround predictions")
