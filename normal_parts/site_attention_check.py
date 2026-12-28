"""Learn attention on four normal collections, test on the fifth."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement import Agreement
from .site_agreement_check import normal, overlap
from .site_attention import Profile, fit, maps


def prepare(root):
    model = Agreement(normal(root, "train"))
    val = normal(root, "validation")
    profile = Profile.learn(model)
    return model, val, profile, profile.gram(model, val)


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    groups = {}
    for root in roots:
        groups[root] = prepare(root)
        print(root.name, "ready", flush=True)
    real = []
    for root, (model, val, p, _) in groups.items():
        train = [(v[2], v[3]) for k, v in groups.items() if k != root]
        nets = [fit(train, seed) for seed in (42, 7)]
        weights = [
            1 - p.mask().numpy().astype("f"),
            p.weights(),
            *[p.weights(net) for net in nets],
            *[p.weights(net, shuffle=True) for net in nets],
            *[p.weights(net, radius=2) for net in nets],
        ]
        healthy = np.stack([maps(model, g, weights) for g in val])
        print(root.name, "healthy", len(val), healthy.mean((0, 2, 3)), flush=True)
        rows = []
        for path in sorted(root.glob("test/logical_anomalies/*.png")):
            im = read(path)
            s = maps(model, describe(im), weights)
            truth = load_mask(root, path.parent.name, path, im.shape[:2])
            rows.append(overlap(s, truth))
        print(root.name, "real", len(rows), np.mean(rows, 0), flush=True)
        real.extend(rows)
    print("overall", len(real), np.mean(real, 0))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[1:])))
