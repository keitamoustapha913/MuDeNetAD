"""Rebuild confidence models and verify predicted areas and overlaps."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_manifold import Crowd, choose
from .site_surround import Surround
from .site_trust import Trust


def evaluate(root, surround, train):
    model = Trust.fit(surround, train)
    rows = {k: {} for k in model.methods()}
    for p in sorted(root.glob("test/*/*.png")):
        for tag, mask in model.options(read(p)).items():
            rows[tag].update(recount([p], root, [mask]))
    return rows


def collect(roots, extra=False):
    starts = ((17, 23), (37, 53)) if extra else ((42, 7), (13, 31))
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
        best, _ = choose(models, val)
        print(root.name, best, flush=True)
        data[root.name] = None
        if best is not None:
            data[root.name] = evaluate(
                root, Surround.fit(models[best], train, val, starts=starts), train
            )
            print({k: len(v) for k, v in data[root.name].items()}, flush=True)
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    name = "site_trust_extra" if args.extra else "site_trust"
    if collect(args.roots, args.extra) != archive(name):
        raise ValueError("Different trust predictions")
