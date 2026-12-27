"""Recount regional support outlines for the single-mode spatial route."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .block_extent_check import measure as recount
from .extent_mass_results import read
from .link_check import collect
from .site_density import regions
from .site_mix import describe
from .site_outlier import measure
from .site_route import candidate


def run(root):
    train, q, n, paths, shape = collect(root, describe)
    masks = regions(train)
    if len(masks) < 2:
        return None
    data = {}
    for seed in (42, 7):
        f = measure(train, q, n, seed, masks)
        fields = {str(i): (f, c) for i, c in enumerate((0.2, 0.3, 0.4, 0.5, 0.6))}
        rows = recount(root, paths, shape, fields, read("block_joint")[root.name])
        data[str(seed)] = {
            k: [round(float(v.max()), 5), *[r[str(i)] for i in range(len(fields))]]
            for (k, r), v in zip(rows.items(), f, strict=True)
        }
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)
    routes = read("site_set")
    groups = read("site_hide")
    if [r.name for r in roots] != sorted(routes):
        raise ValueError("Supply all five collections")
    data = {}
    for root in roots:
        info = routes[root.name][0]
        route = candidate(
            info["separation"], info.get("validation", 0), info.get("stable", 0)
        )
        data[root.name] = (
            run(root)
            if route == "spatial" and len(groups[root.name]["counts"]) == 1
            else None
        )
    with lzma.open("normal_parts_site_outlier.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
