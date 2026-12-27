"""Fit shared 32 by 32 outlines and measure them on the same photographs."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .block_extent import fit, pairs, predict
from .block_extent_check import measure
from .extent_mass_results import read
from .link_check import collect
from .site_fine import fine, strength


def run(roots):
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five products")
    sets = {"region": [], "mild": []}
    batches = []
    for root in roots:
        train, query, n, paths, shape = collect(root, fine)
        print(root.name, "loaded", flush=True)
        a, b, x = pairs(train, query)
        sets["region"].append(a)
        sets["mild"].append(b)
        batches.append((paths, shape, n, x))
        print(root.name, "prepared", flush=True)
    models = {}
    for mode, examples in sets.items():
        for seed in (42, 7):
            models[mode + str(seed)] = fit(examples, seed)
            print(mode, seed, "trained", flush=True)
    result = {}
    for root, (paths, shape, n, x) in zip(roots, batches, strict=True):
        fields = {}
        scores = {}
        for name, net in models.items():
            grids = predict(net, x)
            scores[name] = strength(grids).tolist()
            for prefix, threshold in (("", 0.5), ("low", 0.25), ("high", 0.75)):
                fields[prefix + name] = (grids[n:], threshold)
        rows = measure(root, paths, shape, fields, prior[root.name])
        result[root.name] = {
            "n": n,
            "keys": list(rows),
            "scores": scores,
            "images": rows,
        }
        print(root.name, "measured", flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_site_fine.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
