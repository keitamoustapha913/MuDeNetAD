"""Repeat the pixel vote with four additional training starts."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_manifold import Crowd, choose
from .site_manifold_vote import PRIMARY, REPEAT, Consensus


def evaluate(root, model):
    rows = {f"{r}_{n}": {} for r in (8, 10) for n in (1, 2, 3)}
    for path in sorted(root.glob("test/*/*.png")):
        for tag, mask in model.options(read(path)).items():
            rows[tag].update(recount([path], root, [mask]))
    return rows


def compare(root, model, train, val):
    return {
        key: evaluate(root, Consensus.fit(model, train, val, seeds))
        for key, seeds in (("primary", PRIMARY), ("repeat", REPEAT))
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    saved = archive("site_manifold_vote")
    for root in map(Path, sys.argv[1:]):
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
        best, _ = choose(models, val)
        result = None if best is None else compare(root, models[best], train, val)
        if result != saved.get(root.name):
            raise ValueError("Different component votes")
        print(root.name, "verified", flush=True)
