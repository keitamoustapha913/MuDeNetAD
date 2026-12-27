"""Evaluate neural and direct substitution gains under a common alarm."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .bag_decoder import learn, score
from .bag_decoder_check import gate
from .bag_repair import prepare
from .five_product_audit import COUNTS
from .link_check import collect, score_maps

MODES = {
    "fixed": [0],
    "assigned": [1],
    "gain": [2],
    "costs": [0, 1],
    "repair": [0, 2],
    "full": [0, 1, 2, 3],
}


def run(roots, build=prepare, modes=MODES, direct=("fixed", "assigned", "gain")):
    roots = sorted(roots, key=lambda r: r.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    sets = []
    batches = []
    for root in roots:
        train, query, n, paths, shape = collect(root)
        pair, x, energy = build(train, query)
        sets.append(pair)
        batches.append((x, n, paths, shape, energy))
        print(root.name, "features", flush=True)
    predictions = [{} for _ in sets]
    for mode, idx in modes.items():
        subset = [(a[:, idx], b) for a, b in sets]
        for seed in (42, 7):
            net = learn(subset, seed, len(idx))
            for i, (x, n, *_) in enumerate(batches):
                predictions[i][mode + str(seed)] = score(net, x[:, idx], n)
        print(mode, "trained", flush=True)
    out = {}
    for i, root in enumerate(roots):
        x, n, paths, shape, energy = batches[i]
        fields = predictions[i]
        fields["transfer"] = score(learn(sets[:i] + sets[i + 1 :], 42, x.size(1)), x, n)
        for channel, name in enumerate(direct):
            fields[name] = (
                x[:n, channel].flatten(1).amax(1).tolist(),
                x[n:, channel].numpy(),
            )
        records = score_maps(root, paths, shape, fields)
        out[root.name] = {k: gate(records, k, energy, n) for k in fields}
        print(
            root.name,
            {k: round(v["proposal"], 2) for k, v in out[root.name].items()},
            flush=True,
        )
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    results = run([Path(p) for p in sys.argv[1:]])
    with lzma.open("normal_parts_bag_repair_exact.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
