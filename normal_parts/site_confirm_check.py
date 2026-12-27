"""Measure learned conserved properties without reading anomaly masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .extent_mass_results import read
from .link_check import collect
from .site_confirm import measure
from .site_density import regions
from .site_mix import describe
from .site_route import candidate


def run(root):
    train, q, n, paths, _ = collect(root, describe)
    masks = regions(train)
    if len(masks) < 2:
        return None
    data = {
        "keys": [p.parent.name + "/" + p.stem for p in paths],
        "sizes": [int(m.sum()) / m.size for m in masks],
    }
    for s in (42, 7):
        items = []
        for m in masks:
            gain, v = measure(train, q, m, n, s)
            items.append([gain.round(5).tolist(), v.round(5).tolist()])
        data[str(s)] = items
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    routes = read("site_set")
    groups = read("site_hide")
    if sorted(r.name for r in roots) != sorted(routes):
        raise ValueError("Supply all collections")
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
    with lzma.open("normal_parts_site_confirm.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
