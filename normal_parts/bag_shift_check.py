"""Hold the localization network fixed while changing the image-level alarm."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .bag_decoder import learn, score
from .bag_decoder_check import gate
from .bag_shift import prepare, principal
from .five_product_audit import COUNTS
from .link_check import collect, score_maps


def run(roots):
    roots = sorted(roots, key=lambda r: r.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    sets = []
    batches = []
    for root in roots:
        train, query, n, paths, shape = collect(root)
        pair, x, energy = prepare(train, query)
        print(
            root.name,
            "ranks",
            [principal(train[:-160], query[:1], q)[0].shape[-1] for q in (0.95, 0.99)],
            flush=True,
        )
        sets.append(pair)
        batches.append((x, n, paths, shape, energy))
        print(
            root.name,
            "alarms",
            [
                (k, int((v[n : n + COUNTS[root.name][0]] > v[:n].max()).sum()))
                for k, v in energy.items()
            ],
            flush=True,
        )
    models = {str(s): learn(sets, s, 1) for s in (42, 7)}
    result = {}
    for root, (x, n, paths, shape, energy) in zip(roots, batches, strict=True):
        fields = {k: score(model, x, n) for k, model in models.items()}
        records = score_maps(root, paths, shape, fields)
        good = COUNTS[root.name][0]
        result[root.name] = {}
        for name, values in energy.items():
            summary = {s: gate(records, s, values, n) for s in fields}
            summary["validation"] = np.percentile(values[:n], [50, 95, 100]).tolist()
            summary["good"] = np.percentile(
                values[n : n + good], [50, 95, 100]
            ).tolist()
            result[root.name][name] = summary
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    result = run([Path(p) for p in sys.argv[1:]])
    Path("normal_parts_bag_shift_full.json").write_text(
        json.dumps(result, allow_nan=False)
    )
