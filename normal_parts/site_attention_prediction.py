"""Evaluate the training objective on healthy products omitted from each fit."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .site_agreement_check import win
from .site_attention import differences, fit
from .site_attention_check import prepare


def evaluate(model, val, p, nets):
    z = differences((val - model.center) / model.scale, model.bank, 151) / p.scale

    def normalize(w):
        return w / w.sum(1, keepdims=True)

    weights = [
        normalize(1 - p.mask().numpy().astype("f")),
        p.weights() * p.scale,
        *[p.weights(n) * p.scale for n in nets],
        *[p.weights(n, shuffle=True) * p.scale for n in nets],
    ]
    results = []
    for w in weights:
        predicted = z @ w.T
        results.append(
            [
                np.mean((predicted - z) ** 2),
                win(predicted * np.sign(z)).mean(),
                (w * (p.mask(2).numpy())).sum(1).mean(),
            ]
        )
    return np.array(results)


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    groups = {r: prepare(r) for r in roots}
    all_rows = []
    for root, (model, val, p, _) in groups.items():
        train = [(v[2], v[3]) for k, v in groups.items() if k != root]
        nets = [fit(train, seed) for seed in (42, 7)]
        rows = evaluate(model, val, p, nets)
        print(root.name, rows.T, flush=True)
        all_rows.append(rows)
    print("mean", np.mean(all_rows, 0).T)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[1:])))
