"""Fit on four other products and compare to local training on breakfast boxes."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from outline_correspondence import collect, fit, matches
from spill_object_report import metrics, starting
from spill_spatial import prefer


def evaluate(roots, seed, jitter=0.5):
    data = json.loads(Path("spill_spatial_context.txt").read_text())
    name, _, (_, groups) = json.loads(Path("spill_identity_42.txt").read_text())
    tables = starting()
    if len(roots) != 5 or {r.name for r in roots} != set(tables):
        raise ValueError("Expected five collections")
    train = {r.name: collect(r / "train/good", seed, jitter=jitter) for r in roots}
    valid = {
        r.name: collect(r / "validation/good", seed + 1, jitter=jitter) for r in roots
    }
    for mode, rows in [
        ("transfer", np.concatenate([v for k, v in train.items() if k != name])),
        ("local", train[name]),
    ]:
        for rich in (False, True):
            net = fit(rows, seed, rich)
            scores = {}
            for k, v in valid.items():
                correct = matches(net, v[:, :3]) == v[:, 3]
                scores[k] = [
                    round(float(correct[v[:, 3] == i].mean()), 4) for i in (0, 1)
                ]
            results = []
            for idx, (_, records) in enumerate(groups):
                changes = {}
                for k, (counts, ratio, *_) in records.items():
                    a, pairs = data[k]
                    b, r, h, panel = pairs[idx]
                    if counts[2] != b or a != tables[name][k][2] or r != ratio:
                        raise ValueError("Unexpected data")
                    if matches(net, [(a, b, h)])[0] and prefer(a, b, h, panel):
                        changes[k] = counts
                results.append(
                    [
                        sorted(changes),
                        *metrics(tables | {name: tables[name] | changes}, name),
                    ]
                )
            yield [seed, jitter, mode, rich, len(rows), scores, results]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for row in evaluate(
        list(map(Path, sys.argv[3:])), int(sys.argv[1]), float(sys.argv[2])
    ):
        print(json.dumps(row, allow_nan=False), flush=True)
