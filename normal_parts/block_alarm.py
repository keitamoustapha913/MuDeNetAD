"""Measure whether a spatial warning is diluted by a whole-image inventory score."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .bag_decoder import learn
from .bag_decoder_check import gate
from .block_predict import prepare
from .five_product_audit import COUNTS
from .link_check import collect, score_maps


def alarms(field):
    ordered = np.sort(field.reshape(len(field), -1), axis=1)
    return {
        "peak": ordered[:, -1],
        "area": ordered[:, -8:].mean(1),
        "mean": ordered.mean(1),
    }


@torch.no_grad()
def decode(model, x):
    return torch.nn.functional.softplus(
        torch.cat([model(b)[:, 0] for b in x.split(32)])
    ).numpy()


def run(paths, *, records=False):
    roots = sorted(map(Path, paths), key=lambda p: p.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Supply five products")
    sets = []
    batches = []
    for root in roots:
        train, query, n, paths, shape = collect(root)
        pair, x, energy = prepare(train, query)
        sets.append(pair)
        batches.append((x, energy, n, paths, shape))
        print(root.name, flush=True)
    models = {}
    for mode, idx in [("position", [0]), ("all", [0, 1, 2, 3]), ("without", [0, 1, 2])]:
        for s in [42, 7]:
            models[mode + str(s)] = (
                learn([(x[:, idx], y) for x, y in sets], s, len(idx)),
                idx,
            )
    result = {}
    for i, root in enumerate(roots):
        x, energy, n, paths, shape = batches[i]
        grids = {k: decode(net, x[:, idx]) for k, (net, idx) in models.items()}
        for s in [42, 7]:
            grids["transfer" + str(s)] = decode(
                learn(sets[:i] + sets[i + 1 :], s, 4), x
            )
        grids["tile"] = x[:, 1].numpy()
        grids["learned"] = x[:, 3].numpy()
        fields = {k: (v[:n].max((1, 2)), v[n:]) for k, v in grids.items()}
        rows = score_maps(root, paths, shape, fields)
        if records:
            result[root.name] = {
                "n": n,
                "energy": energy.tolist(),
                "scores": {k: alarms(v)["mean"].tolist() for k, v in grids.items()},
                "images": {
                    key: [truth, {k: [a[1], a[4], a[5]] for k, a in maps.items()}]
                    for key, (truth, maps) in rows.items()
                },
            }
            continue
        result[root.name] = {
            k + "_" + mode: gate(rows, k, a, n)
            for k, v in grids.items()
            for mode, a in {"inventory": energy, **alarms(v)}.items()
        }
        print(root.name, "scored", flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    records = sys.argv[1:2] == ["--records"]
    results = run(sys.argv[2:] if records else sys.argv[1:], records=records)
    name = "block_joint" if records else "block_alarm"
    with lzma.open(f"normal_parts_{name}.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
