"""Compare the conserved feature against raw patch totals."""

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
from .site_balance import fit, measure, outline
from .site_density import regions
from .site_mix import describe


def run(root, prior):
    train, query, n, paths, shape = collect(root, describe)
    masks = regions(train)
    print(root.name, len(masks), flush=True)
    records = []
    outputs = {}
    for i, mask in enumerate(masks):
        item = {"stats": {}}
        for seed in (42, 7):
            model = fit(train, mask, seed)
            for control in [True, False] if seed == 42 else [False]:
                ratio, best, any_feature, stats = measure(
                    model, query, mask, n, control, True
                )
                item["stats"]["raw" if control else str(seed)] = stats
                item["raw" if control else str(seed)] = [
                    ratio,
                    np.column_stack([best, any_feature])
                    .astype(float)
                    .round(4)
                    .tolist(),
                ]
        print(
            i, [np.round(item["stats"][s], 4).tolist() for s in ("42", "7")], flush=True
        )
        records.append(item)
        outputs[str(i)] = (
            np.broadcast_to(outline(mask), (len(paths), *mask.shape)),
            0.5,
        )
    rows = recount(root, paths, shape, outputs, prior)
    return {"records": records, "images": rows, "keys": list(rows)}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five collections")
    data = {r.name: run(r, prior[r.name]) for r in roots}
    with lzma.open("normal_parts_site_balance.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
