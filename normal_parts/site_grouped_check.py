"""Measure recovery of held-out healthy patches and localization of real conflicts."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement_check import overlap, win
from .site_attention import fit as original
from .site_attention_check import prepare
from .site_grouped import fit, swaps, weights
from .site_withhold import predict


def test_swaps(model, val, p, maps):
    idx, corrupted, target = swaps(model, val, p, 733, ellipse=True)
    rows = []
    for w in maps:
        a = w * p.scale
        a = a / a.sum(1, keepdims=True)
        pred = (a[idx.numpy()] * corrupted.numpy()).sum(1)
        rows.append(
            [
                np.mean((pred - target.numpy()) ** 2),
                win(pred * target.numpy()).mean(),
                (a * p.mask(2).numpy()).sum(1).mean(),
            ]
        )
    return np.array(rows).T


def run(roots, *, scale_control=False):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    groups = {}
    for root in roots:
        model, val, p, gram = prepare(root)
        groups[root] = model, val, p, gram, swaps(model, val, p, 171)
        print(root.name, "ready", flush=True)
    real = []
    stats = []
    for root, (model, val, p, _, _) in groups.items():
        training = [v[2:] for k, v in groups.items() if k != root]
        seeds = (42, 7)
        old = [original([t[:2] for t in training], seed) for seed in seeds]
        clean = [fit(training, seed, clean=True) for seed in seeds]
        nets = [fit(training, seed) for seed in seeds]
        maps = [
            1 - p.mask().numpy().astype("f"),
            1 - p.mask(2).numpy().astype("f"),
            *[p.weights(n) for n in old],
            *[weights(p, n) for n in clean],
            *[weights(p, n) for n in nets],
            *[weights(p, n, True) for n in nets],
        ]
        if scale_control:
            # Standardizing a source changes its effective contribution to retrieval.
            uniform = maps[0]
            maps = [uniform, uniform / p.scale, *[w * p.scale for w in maps[2:]]]
        result = test_swaps(model, val, p, maps)
        stats.append(result)
        print(root.name, "ellipse", result, flush=True)
        rows = []
        for path in sorted(root.glob("test/logical_anomalies/*.png")):
            im = read(path)
            s = predict(model, describe(im), maps)
            truth = load_mask(root, path.parent.name, path, im.shape[:2])
            rows.append(overlap(s, truth))
        print(root.name, "real", len(rows), np.mean(rows, 0), flush=True)
        real.extend(rows)
    print("mean", np.mean(stats, 0), "overall", len(real), np.mean(real, 0))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=5)
    parser.add_argument("--scale-control", action="store_true")
    args = parser.parse_args()
    run(args.roots, scale_control=args.scale_control)
