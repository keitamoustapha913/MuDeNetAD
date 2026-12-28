"""Compare exclusions learned without specifying a component shape or radius."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement_check import overlap
from .site_attention import fit
from .site_attention_check import prepare
from .site_withhold import alternatives, predict


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct roots")
    groups = {r: prepare(r) for r in roots}
    all_rows = []
    for root, (model, _, p, _) in groups.items():
        train = [(v[2], v[3]) for k, v in groups.items() if k != root]
        nets = [fit(train, seed) for seed in (42, 7)]
        weights = alternatives(p, nets)
        print(root.name, "hidden", 256 - np.stack(weights).sum(-1).mean(1), flush=True)
        rows = []
        for path in sorted(root.glob("test/logical_anomalies/*.png")):
            im = read(path)
            s = predict(model, describe(im), weights)
            truth = load_mask(root, path.parent.name, path, im.shape[:2])
            rows.append(overlap(s, truth))
        print(root.name, "real", len(rows), np.mean(rows, 0), flush=True)
        all_rows.extend(rows)
    print("overall", len(all_rows), np.mean(all_rows, 0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[1:])))
