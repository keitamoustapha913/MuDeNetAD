"""Compare learned presence and prior composition scoring on identical regions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .block_extent_check import measure
from .extent_mass_results import read
from .link_check import collect
from .site_mix import describe
from .site_mix import propose as composition
from .site_presence import propose, regions


def run(roots, control=False):
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five products")
    result = {}
    for root in roots:
        train, query, n, paths, shape = collect(root, describe)
        scores = {}
        fields = {}
        masks = regions(train)
        areas = [int(m.sum()) for m in masks]
        for seed in (42, 7):
            if control:
                v, grids, _ = composition(train, query, n, seed, masks=masks)
            else:
                v, grids = propose(train, query, n, masks, seed)
            scores[str(seed)] = v.tolist()

            for index in range(4):
                fields[str(seed) + "_" + str(index)] = (grids[:, index], 0.5)
            print(root.name, seed, areas, flush=True)
        rows = measure(root, paths, shape, fields, prior[root.name])
        result[root.name] = {
            "n": n,
            "keys": list(rows),
            "sizes": areas,
            "scores": scores,
            "images": rows,
        }
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    control = sys.argv[1:2] == ["--control"]
    data = run(
        sorted(map(Path, sys.argv[1 + int(control) :]), key=lambda r: r.name), control
    )
    name = "site_overlap" if control else "site_presence"
    with lzma.open("normal_parts_" + name + ".xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
