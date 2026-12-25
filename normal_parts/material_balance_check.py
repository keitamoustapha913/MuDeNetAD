"""Measure standalone recovery of normal material partitions across products."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .material_balance import (
    MaterialBalance,
    boundaries,
    project,
    rectangles,
    reduce_image,
    scores,
)
from .set_context_check import auc


def evaluate(root, seed):
    def data(folder):
        return np.stack(
            [reduce_image(read(p)) for p in sorted((root / folder).glob("*.png"))]
        )

    train = data("train/good")
    val = data("validation/good")
    good = data("test/good")
    test = np.concatenate([good, data("test/logical_anomalies")])
    paths = sorted((root / "test/logical_anomalies").glob("*.png"))
    shape = read(paths[0]).shape[:2]
    masks = [np.zeros(shape, bool)] * len(good) + [
        load_mask(root, p.parent.name, p, shape) for p in paths
    ]
    result = {}
    for mode in ("random", "intact", "mixed"):
        net = MaterialBalance.learn(
            train, seed, steps=0 if mode == "random" else 400, shuffle=mode == "mixed"
        )
        a, b, c = map(net.response, (train, val, test))
        rows, cols = boundaries(a, 2), boundaries(a, 1)

        def spread(x):
            return float(x.sum((1, 2)).var() / x.var(0).sum())

        def uniform(size, cuts):
            return (
                np.rint(np.linspace(0, size, len(cuts) + 2)).astype(int)[1:-1].tolist()
            )

        controls = {}
        grid = a.shape[1:]
        for name, ys, xs in [
            ("whole", [], []),
            ("uniform", uniform(grid[0], rows), uniform(grid[1], cols)),
            ("learned", rows, cols),
        ]:
            boxes = rectangles(grid, ys, xs)
            z, limit = scores(a, b, c, boxes)
            peaks = abs(z).max(1)
            counts = []
            for active, truth in zip(abs(z) > limit, masks, strict=True):
                pred = project(boxes, active, shape, grid)
                counts.append(
                    (int(truth.sum()), int((truth & pred).sum()), int(pred.sum()))
                )
            t, h, p = np.array(counts).T
            controls[name] = {
                "auc": auc(peaks[: len(good)], peaks[len(good) :]),
                "limit": limit,
                "pixels": [int(v.sum()) for v in (t, h, p)],
                "dice": float(200 * h.sum() / (t.sum() + p.sum())),
                "mean": float(np.mean(200 * h[t > 0] / (t + p)[t > 0])),
                "misses": int(((h == 0) & (t > 0)).sum()),
                "clean": int((p[t == 0] > 0).sum()),
            }
        result[mode] = {
            "rows": rows,
            "cols": cols,
            "train": spread(a),
            "val": spread(b),
            "controls": controls,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(evaluate(args.root, args.seed), allow_nan=False))
