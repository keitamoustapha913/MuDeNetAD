"""Evaluate paired region warnings against held-out masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .block_extent_check import measure as recount
from .extent_mass_results import read
from .link_check import collect
from .site_exchange import measure, outline
from .site_mix import describe
from .site_route import candidate


def run(root):
    train, q, n, paths, shape = collect(root, describe)
    masks, values = measure(train, q, n)
    if not masks:
        return None
    fields = {
        f"{i},{j}": (
            np.broadcast_to(outline(masks, i, j), (len(paths), *masks[0].shape)),
            0.5,
        )
        for i in range(len(masks))
        for j in range(i)
    }
    rows = recount(root, paths, shape, fields, read("block_joint")[root.name])
    return {
        "keys": list(rows),
        "rows": rows,
        "scores": {s: v.tolist() for s, v in values.items()},
    }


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
    with lzma.open("normal_parts_site_exchange.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
