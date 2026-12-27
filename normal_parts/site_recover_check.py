"""Refit normal references and compare all new counts against replay."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .data import read as image
from .site_bruise_check import recount
from .site_recover import learn
from .site_recover_results import prior, read, runs


def check(root, seed, before, after, material):
    paths = sorted(root.glob("test/*/*.png"))
    empty = [p for p in paths if not before[p.parent.name + "/" + p.stem][2]]
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    predict = learn(train, val, seed, material_route=material)

    def proposals():
        for p in empty:
            im = image(p)
            yield predict(im, np.zeros(im.shape[:2], bool))

    observed = recount(empty, root, proposals())
    if {**before, **observed} != after:
        raise ValueError("Different predictions")
    print(root.name, seed, len(empty), "empty masks checked", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    routes = read("site_outlier")
    initial = prior()
    final = runs()
    for root in map(Path, sys.argv[1:]):
        for s, (d, _) in initial.items():
            check(
                root,
                int(s),
                d[root.name],
                final[s][0][root.name],
                bool(routes[root.name]),
            )
