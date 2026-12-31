"""Reverse transfer sources and compare the resulting single-vacancy predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .role_sharpness import experiment
from .role_vacancy_check import GROUPS
from .set_completion import hide_one
from .shared_completion import LayoutMemory
from .shared_completion_check import locate, rmse
from .soft_layout import OccupancyNet, examples


def check(row, sources, seed):
    train = row["train"]
    memory = LayoutMemory.learn(train[:, :-1, :2])
    val = row["val"][:, :-1, :2]
    x, y = hide_one(row["good"][:, :-1, :2])
    threshold = (
        np.quantile(train[:, -2, 2], 0.1) + np.quantile(train[:, -1, 2], 0.9)
    ) / 2
    candidates = []
    for group in GROUPS:
        for points in row[group]:
            visible = points[points[:, 2] >= threshold, :2]
            if len(visible) == train.shape[1] - 2:
                candidates.append(visible)

    def evaluate(fit, order):
        model = fit(order, seed)
        predict, _ = experiment(order, seed, model, memory, val)
        # Match the one-photo batch used at inference.
        centers = [predict(v[None])["calibrated"][0] for v in candidates]
        return (
            predict(x)["calibrated"],
            predict(val[:, :-1])["calibrated"],
            np.asarray(centers).reshape(-1, 2),
        )

    def changed(a, b):
        return [int(np.any(u != v, axis=1).sum()) for u, v in zip(a, b, strict=True)]

    original = evaluate(OccupancyNet.fit, sources)
    reverse = evaluate(OccupancyNet.fit, sources[::-1])
    stable = evaluate(OccupancyNet.transfer, sources)
    reversed_stable = evaluate(OccupancyNet.transfer, sources[::-1])
    if any(changed(stable, reversed_stable)):
        raise AssertionError("Reversing sources changed a transferred position")
    return {
        "counts": list(map(len, original)),
        "previous_reversal": changed(original, reverse),
        "transfer_reversal": changed(stable, reversed_stable),
        "upgrade": changed(original, stable),
        "rmse": [rmse(y, run[0]) for run in (original, reverse, stable)],
    }


def audit(rows, seed):
    sets = [examples(row["train"][:, :-1, :2]) for row in rows.values()]
    return {
        name: check(row, sets[:i] + sets[i + 1 :], seed)
        for i, (name, row) in enumerate(rows.items())
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    if (
        len({root.name for root in args.roots}) != len(args.roots)
        or len(args.roots) < 2
    ):
        parser.error("Provide at least two distinct collections")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    rows = {root.name: locate(root, args.seed) for root in args.roots}
    print(json.dumps(audit(rows, args.seed), allow_nan=False, indent=2))
