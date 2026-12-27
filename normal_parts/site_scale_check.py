"""Compare location calibration before and after the shared classifier."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .five_product_audit import COUNTS
from .link_check import collect
from .site_match import learn, maps, prepare
from .site_scale import scans, standardize


def run(roots):
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    pairs = []
    batches = []
    for root in roots:
        train, query, n, paths, _ = collect(root)
        pair, x = prepare(train, query)
        pairs.append(pair)
        batches.append((x, n, paths))
        print(root.name, "prepared", flush=True)
    scaled = [(standardize(a, a), standardize(a, b)) for a, b in pairs]

    def fit(data):
        return {str(s): learn(data, s) for s in (42, 7)}

    raw, normalized = fit(pairs), fit(scaled)
    result = {}
    for root, (real, _), (x, n, paths) in zip(roots, pairs, batches, strict=True):
        reference = maps(real, raw)
        fields = maps(x, raw)
        scores = {}
        for name, value in fields.items():
            scores["raw" + name] = scans(value)
            scores["post" + name] = scans(standardize(reference[name], value))
        for name, value in maps(standardize(real, x), normalized).items():
            if name in normalized:
                scores["pre" + name] = scans(value)
        result[root.name] = {
            "n": n,
            "keys": [p.parent.name + "/" + p.stem for p in paths],
            "scores": {k: v.tolist() for k, v in scores.items()},
        }
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_site_scale.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
