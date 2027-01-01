"""Compare count failures with and without partial visibility supervision."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from moving_evidence import candidates, decisions, fit, strengths, tensor
from normal_parts.data import load_normals, read
from normal_parts.patch_search import PatchSearch


def collect(images, search):
    pts, tiles = zip(*(candidates(im, search) for im in images), strict=True)
    return np.stack(pts), tensor(tiles)


def check(root):
    train = load_normals(root / "train/good")
    search = PatchSearch.learn(train)
    if search is None:
        return [root.name, len(train), None]
    k = search.count
    _, bank = collect(train, search)
    valid, held = collect(load_normals(root / "validation/good"), search)
    paths = sorted((root / "test").glob("*/*.png"))
    test, observed = collect((read(p) for p in paths), search)
    keys = [p.parent.name + "/" + p.stem for p in paths]

    def run(v, t):
        limits, missing, extra = decisions(v, t, k)
        return [
            limits,
            [key for key, flag in zip(keys, missing, strict=True) if flag],
            [key for key, flag in zip(keys, extra, strict=True) if flag],
        ]

    results = {"rank": run(valid[:, :, 2], test[:, :, 2])}
    for seed in (42, 7):
        for partial in (False, True):
            net = fit(bank, k, seed, partial)
            results[f"{seed}_{int(partial)}"] = run(
                strengths(net, held), strengths(net, observed)
            )
    return [root.name, len(train), [k, search.outer, len(held), len(paths), results]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps(check(root), allow_nan=False), flush=True)
