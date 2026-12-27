"""Score variant disagreement using each collection's normal photos."""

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
from .site_variant import describe, discover, fit, predict


def run(roots, trainer=fit, scorer=predict, minimum=None):
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five products")
    result = {}
    for root in roots:
        train, query, n, paths, shape = collect(root, describe)
        quality, labels = discover(train)
        counts = np.bincount(labels).tolist()
        print(root.name, quality, counts, flush=True)
        if minimum is not None and quality <= minimum:
            result[root.name] = {"quality": quality, "counts": counts}
            continue
        scores = {}
        masks = {}
        for seed in (42, 7):
            net = trainer(train, labels, seed)
            score, fields = scorer(net, train, labels, query)
            scores[str(seed)] = score.tolist()
            for j, name in enumerate(("appearance", "weighted", "position")):
                for prefix, t in (("", 0.5), ("low", 0.25)):
                    masks[prefix + name + str(seed)] = (fields[n:, j], t)
        rows = measure(root, paths, shape, masks, prior[root.name])
        result[root.name] = {
            "quality": quality,
            "counts": counts,
            "n": n,
            "keys": list(rows),
            "scores": scores,
            "images": rows,
        }
        print(root.name, "scored", flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_site_variant.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
