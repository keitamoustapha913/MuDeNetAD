"""Evaluate complementary local and context scores with each product held out."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement import fit
from .site_agreement_check import overlap, prepare
from .site_rerank import combined


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct roots")
    groups = {r: prepare(r) for r in roots}
    all_rows = []
    for root, (model, _) in groups.items():
        train = [v for r, (_, v) in groups.items() if r != root]
        nets = [fit(train, seed, mixed=True) for seed in (42, 7)]
        rows = []
        for path in sorted(root.glob("test/logical_anomalies/*.png")):
            im = read(path)
            d = model.distances(describe(im))
            orig = model.context(d)
            broken = [(z + len(model.bank) // 2) % len(model.bank) for z in orig]
            truth = load_mask(root, path.parent.name, path, im.shape[:2])
            rows.append([overlap(combined(d, x, nets), truth) for x in (orig, broken)])
        print(root.name, "real", len(rows), np.mean(rows, 0), flush=True)
        all_rows.extend(rows)
    print("overall", len(all_rows), np.mean(all_rows, 0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[1:])))
