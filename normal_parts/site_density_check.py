"""Evaluate neural membership and region unions on all five collections."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .block_extent_check import measure
from .extent_mass_results import read
from .link_check import collect
from .site_density import fields, fit, proposals, regions
from .site_mix import describe


def run(root, prior):
    train, query, n, paths, shape = collect(root, describe)
    masks = regions(train)
    print(root.name, [int(m.sum()) for m in masks], flush=True)
    if len(masks) < 2:
        return None
    scores = {}
    outputs = {}
    active = {}
    for seed in (42, 7):
        model = fit(train, masks, seed)
        values, chosen, full, local = proposals(model, query, masks, n)
        active[str(seed)] = chosen.tolist()
        outputs[f"{seed}_full"] = (full, 0.5)
        outputs[f"{seed}_local"] = (local, 0.5)
        scores[str(seed)] = values.astype(float).round(5).tolist()
        for ratio in (0.5, 0.75, 1.0):
            outputs[f"{seed}_{ratio}"] = (fields(masks, values, ratio), 0.5)
    rows = measure(root, paths, shape, outputs, prior)
    return {"active": active, "images": rows, "scores": scores, "keys": list(rows)}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five collections")
    data = {r.name: run(r, prior[r.name]) for r in roots}
    with lzma.open("normal_parts_site_density.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
