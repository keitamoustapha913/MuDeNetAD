"""Refit the automatic selector and compare live predictions to the component checks."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS, audit
from .site_route import Inspector, Shared, bank


def load(paths):
    return [read(p) for p in paths]


def run(roots, seed):
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    train = [sorted(r.glob("train/good/*.png")) for r in roots]
    shared = Shared.learn([bank(map(read, paths)) for paths in train], seed)
    data = {}
    for root, paths in zip(roots, train, strict=True):
        model = Inspector.learn(
            shared, load(paths), load(sorted(root.glob("validation/good/*.png"))), seed
        )
        test = sorted(root.glob("test/*/*.png"))
        rows = {}
        for p, m in zip(test, model.inspect(load(test)), strict=True):
            group = p.parent.name
            t = (
                load_mask(root, group, p, m.shape)
                if group != "good"
                else np.zeros_like(m)
            )
            rows[group + "/" + p.stem] = [
                int(t.sum()),
                int((t & m).sum()),
                int(m.sum()),
            ]
        print(seed, root.name, type(model.model).__name__, len(rows), flush=True)
        data[root.name] = rows
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    seed = int(sys.argv[1])
    rows = run(sorted(map(Path, sys.argv[2:]), key=lambda r: r.name), seed)
    for name, g, v in audit(rows):
        if g == "logical_anomalies" or name == "all":
            print(name, g, v, flush=True)
    from .site_route_results import current, with_frame

    expected = with_frame(current(str(seed)), str(seed))
    if rows != expected:
        raise ValueError(
            [
                (n, k, r, expected[n][k])
                for n, d in rows.items()
                for k, r in d.items()
                if r != expected[n][k]
            ][:5]
        )
    print("All counts reproduced", seed, flush=True)
