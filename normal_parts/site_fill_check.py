"""Record fill-boundary measurements separately from annotation overlaps."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .block_extent_check import measure
from .extent_mass_results import read
from .link_check import collect
from .site_fill import learn
from .site_hide import describe


def run(root, prior):
    train, query, n, paths, shape = collect(root, describe)
    anchor = read("site_anchor")[root.name]
    evidence = None
    if anchor:
        if (
            anchor["keys"] != [p.parent.name + "/" + p.stem for p in paths]
            or anchor["n"] != n
        ):
            raise ValueError("Different photos")
        evidence = np.asarray(anchor["scores"])
    outputs = {}
    scores = {}
    for seed in (42, 7):
        result = learn(train, query, n, seed, evidence)
        print(root.name, seed, result and result[3], flush=True)
        if result is None:
            return None
        change, empty, fields, meta, agreement = result
        scores[str(seed)] = [change.tolist(), empty.tolist(), meta, agreement]
        for j in range(fields.shape[1]):
            outputs[f"{seed}_{j}"] = (fields[:, j].astype("f"), 0.5)
    rows = measure(root, paths, shape, outputs, prior)
    return {"images": rows, "keys": list(rows), "scores": scores}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five collections")
    data = {r.name: run(r, prior[r.name]) for r in roots}
    with lzma.open("normal_parts_site_fill.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
