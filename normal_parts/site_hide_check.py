"""Compare the two views with and without masking high-variation regions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .block_extent_check import measure
from .discovery import appearance_modes
from .extent_mass_results import read
from .link_check import collect
from .site_hide import describe, detail, fit, score, split


def run(roots):
    prior = read("block_joint")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five products")
    result = {}
    for root in roots:
        train, query, n, paths, shape = collect(root, describe)
        labels = appearance_modes(train)
        counts = np.bincount(labels).tolist()
        print(root.name, counts, flush=True)
        record = {"counts": counts}
        result[root.name] = record
        if len(counts) < 2:
            continue
        means, variation, strong, hidden = split(train, labels)
        if not strong.any() or hidden.all():
            continue
        scores = {}
        for prefix, mask in (("visible", np.zeros_like(hidden)), ("", hidden)):
            x = detail(train, mask)
            z = detail(query, mask)
            for s in (42, 7):
                net = fit(x, labels, s)
                v = score(net, z, means, strong, query)
                scores[prefix + str(s)] = v.tolist()
                print(prefix, s, v[:n, 2].sum(), v[n:, 2].sum(), flush=True)
        field = np.broadcast_to(variation, (len(paths), *variation.shape))
        rows = measure(
            root,
            paths,
            shape,
            {str(t): (field, t) for t in (0.1, 0.2, 0.3)},
            prior[root.name],
        )
        record.update(n=n, keys=list(rows), scores=scores, images=rows)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))
    with lzma.open("normal_parts_site_hide.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
