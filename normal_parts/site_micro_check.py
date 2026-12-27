"""Compare neural spot localization against direct palette distance."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .block_extent_check import measure
from .extent_mass_results import read
from .link_check import collect
from .site_fine import strength
from .site_micro import examples, fields, fit, lookup, reduce_image


def run(roots):
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five products")
    sets = []
    batches = []
    for root in roots:
        train, query, n, paths, shape = collect(root, reduce_image)
        tables = lookup(train[:-96])
        sets.append(examples(tables, train[-96:]))
        batches.append((tables, query, n, paths, shape))
        print(root.name, "prepared", flush=True)
    nets = {str(s): fit(sets, s) for s in (42, 7)}
    result = {}
    for root, (tables, query, n, paths, shape) in zip(roots, batches, strict=True):
        maps = fields(tables, query, nets)
        scores = {name: strength(grid).tolist() for name, grid in maps.items()}
        masks = {
            prefix + name: (grid[n:], threshold)
            for name, grid in maps.items()
            for prefix, threshold in (("", 0.5), ("low", 0.25))
        }
        rows = measure(root, paths, shape, masks, prior[root.name])
        result[root.name] = {
            "n": n,
            "keys": list(rows),
            "scores": scores,
            "images": rows,
        }
        print(root.name, "scored", flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_site_micro.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
