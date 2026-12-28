"""Compare translation and exposure correction across five held-out collections."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .site_agreement import Agreement, fit, scores
from .site_agreement_check import overlap, win
from .site_fixture import Fixture, coverage, recover


def prepare(root):
    paths = sorted(root.glob("train/good/*.png"))
    fixture = Fixture.learn(read(p) for p in paths[:: max(1, len(paths) // 32)][:32])
    train = np.stack([fixture.transform(read(p))[0] for p in paths], axis=1)
    val = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    print(
        root.name,
        "change",
        len(val),
        np.mean([recover(fixture, im) for im in val], 0),
        flush=True,
    )
    check = np.stack([fixture.transform(im)[0] for im in val], axis=1)
    groups = []
    for a, b in zip(train, check, strict=True):
        model = Agreement(a)
        groups.append((model, model.pairs(b)))
    return fixture, groups


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct roots")
    groups = {r: prepare(r) for r in roots}
    for root, (fixture, variants) in groups.items():
        methods = []
        for j, (model, pairs) in enumerate(variants):
            train = [v[j][1] for r, (_, v) in groups.items() if r != root]
            nets = [fit(train, seed, mixed=True) for seed in (42, 7)]
            z = scores(pairs, nets)[[0, 4, 5]]
            print(
                root.name,
                j,
                "swap",
                len(pairs),
                win(z[:, :, 1] - z[:, :, 0]).mean((1, 2, 3)),
                flush=True,
            )
            methods.append((model, nets))
        rows = []
        for path in sorted(root.glob("test/logical_anomalies/*.png")):
            im = read(path)
            grids, shift = fixture.transform(im)
            truth = load_mask(root, path.parent.name, path, im.shape[:2])
            aligned = coverage(truth, shift)
            row = []
            for j, ((model, nets), grid) in enumerate(zip(methods, grids, strict=True)):
                d = model.distances(grid)
                s = scores(model.evidence(d, model.context(d)), nets)[[0, 4, 5]]
                row.append(
                    overlap(s, aligned if j else truth, original_area=truth.sum())
                )
            rows.append(row)
        print(root.name, "real", len(rows), np.mean(rows, 0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[1:])))
