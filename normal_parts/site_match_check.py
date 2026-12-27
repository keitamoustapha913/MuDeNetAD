"""Fit normal patch relationships and record unlabeled alarm strengths."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .five_product_audit import COUNTS
from .link_check import collect
from .site_match import alarms, learn, maps, prepare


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
        print(root.name, "features", flush=True)
    shared = {str(s): learn(pairs, s) for s in (42, 7)}
    result = {}
    for i, root in enumerate(roots):
        x, n, paths = batches[i]
        models = {
            **shared,
            **{
                "transfer" + str(s): learn(pairs[:i] + pairs[i + 1 :], s)
                for s in (42, 7)
            },
        }
        fields = maps(x, models)
        scores = {name: alarms(grid).round(6).tolist() for name, grid in fields.items()}
        result[root.name] = {
            "n": n,
            "keys": [p.parent.name + "/" + p.stem for p in paths],
            "scores": scores,
        }
        print(root.name, "scored", flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_site_match.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
