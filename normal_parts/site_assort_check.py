"""Apply the normal routing decisions, then score repeated local appearances."""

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
from .site_assort import fit, measure
from .site_density import regions
from .site_mix import describe
from .site_route import candidate


def run(root, prior):
    train, query, n, paths, shape = collect(root, describe)
    masks = regions(train)
    out = {}
    scores = []
    for j, m in enumerate(masks):
        item = {}
        for seed in (42, 7):
            model = fit(train, m, seed)
            item[str(seed)] = (
                measure(model, query, m, n).astype(float).round(4).tolist()
            )
            if seed == 42:
                item["raw"] = (
                    measure(model, query, m, n, True).astype(float).round(4).tolist()
                )
        scores.append(item)
        out[str(j)] = (np.broadcast_to(m.astype("f"), (len(paths), *m.shape)), 0.5)
        print(j, m.sum(), flush=True)
    rows = recount(root, paths, shape, out, prior)
    return {"images": rows, "keys": list(rows), "scores": scores}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)
    prior = read("block_joint")
    routes = read("site_set")
    groups = read("site_hide")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply five collections")
    data = {}
    for root in roots:
        info = routes[root.name][0]
        route = candidate(
            info["separation"], info.get("validation", 0), info.get("stable", 0)
        )
        data[root.name] = (
            run(root, prior[root.name])
            if route == "spatial" and len(groups[root.name]["counts"]) == 1
            else None
        )
    with lzma.open("normal_parts_site_assort.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
