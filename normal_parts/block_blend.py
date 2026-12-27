"""Simulate mild exchanges and estimate which responses recur on healthy products."""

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


def adjust(grids, n):
    """Discount locations with a high response on independent healthy photos."""
    healthy = grids[:n]
    center = healthy.mean(0)
    return grids / (center + 0.05)


def run(roots):
    prior = read("block_joint")
    ref = read("block_extent")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five products")
    sets = {"region": [], "mild": []}
    batches = []
    for root in roots:
        train, query, n, paths, shape = collect(root)
        original, mild, x = pairs(train, query)
        sets["region"].append(original)
        sets["mild"].append(mild)
        batches.append((paths, shape, n, x))
        print(root.name, "features", flush=True)
    models = {k + str(s): fit(v, s) for k, v in sets.items() for s in (42, 7)}
    result = {}
    for root, (paths, shape, n, x) in zip(roots, batches, strict=True):
        fields = {}
        scores = {}
        for name, model in models.items():
            raw = predict(model, x)
            for tag, grid in [(name, raw), ("adj" + name, adjust(raw, n))]:
                for prefix, threshold in [("", 0.5), ("low", 0.25)]:
                    fields[prefix + tag] = (grid[n:], threshold)
                scores[tag] = grid.mean((1, 2)).tolist()
        rows = measure(root, paths, shape, fields, prior[root.name])
        for k, r in rows.items():
            for seed in ("42", "7"):
                if r["region" + seed] != ref[root.name][k]["region" + seed]:
                    raise ValueError("Different baseline")
        result[root.name] = {"images": rows, "scores": scores}
        print(root.name, "scored", flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    data = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_block_blend.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
