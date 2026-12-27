"""Measure region proposals from normal patch-location learning."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .block_extent_check import measure
from .extent_mass_results import read
from .link_check import collect
from .site_mix import describe, propose


def run(roots):
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five products")
    result = {}
    for root in roots:
        train, query, n, paths, shape = collect(root, describe)
        scores = {}
        fields = {}
        sizes = {}
        for seed in (42, 7):
            v, grids, areas = propose(train, query, n, seed)
            scores[str(seed)] = v.tolist()
            sizes[str(seed)] = areas
            for index in range(4):
                fields[str(seed) + "_" + str(index)] = (grids[:, index], 0.5)
            print(root.name, seed, areas, flush=True)
        rows = measure(root, paths, shape, fields, prior[root.name])
        result[root.name] = {
            "n": n,
            "keys": list(rows),
            "sizes": sizes,
            "scores": scores,
            "images": rows,
        }
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_site_mix.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
