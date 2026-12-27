"""Record scores for whole-scene decisions independently of annotations."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .five_product_audit import COUNTS
from .link_check import collect
from .site_match import learn
from .site_scene import prepare


def run(roots):
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Supply all five products")
    pairs = []
    batches = []
    for root in roots:
        train, query, n, paths, shape = collect(root)
        pair, x = prepare(train, query)
        pairs.append(pair)
        batches.append((x, n, paths, shape))
        print(root.name, "prepared", flush=True)
    models = {str(seed): learn(pairs, seed) for seed in (42, 7)}
    result = {}
    for i, (root, (x, n, paths, shape)) in enumerate(zip(roots, batches, strict=True)):
        nets = {
            **models,
            **{
                "transfer" + str(s): learn(pairs[:i] + pairs[i + 1 :], s)
                for s in (42, 7)
            },
        }
        with torch.no_grad():
            scores = {
                name: net(torch.from_numpy(x)).flatten().tolist()
                for name, net in nets.items()
            }
        result[root.name] = {
            "n": n,
            "area": shape[0] * shape[1],
            "keys": [p.parent.name + "/" + p.stem for p in paths],
            "scores": scores,
        }
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_site_scene.xz", "wt") as f:
        json.dump(result, f, allow_nan=False)
