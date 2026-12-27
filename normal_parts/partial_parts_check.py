import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .extent_mass_results import report
from .logical_scan_results import summarize
from .partial_parts import complete, fit, locate, resize
from .peak_set import analyze, discover, observe


def run(root, prior):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    pop = discover(train[::12])
    radius = 2 * pop.radius
    k = pop.count
    proposals, features = map(
        np.stack, zip(*(observe(im, pop) for im in train), strict=True)
    )
    images = [resize(im, radius) for im in train]
    points = (proposals[:, :k, 1:] + 0.5) * 4 / radius - 0.5
    val = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    inputs = np.stack([observe(im, pop)[1] for im in val])
    test = {
        p.parent.name + "/" + p.stem: resize(read(p), radius)
        for p in sorted(root.glob("test/*/*.png"))
    }
    saved = {}
    for seed in (42, 7):
        teacher, expected, rate = analyze(features[:, :k], inputs[:, :k], seed)
        labels = (
            teacher(torch.from_numpy(features[:, :k])).squeeze(-1).detach().numpy() > 0
        ).astype(int)
        print(seed, expected, rate, flush=True)
        for hide in (True, False):
            model = fit(images, points, labels, seed, hide)
            valid = np.stack([locate(model, resize(im, radius), k) for im in val])
            rows = {key: locate(model, im, k) for key, im in test.items()}
            saved[str(seed) + str(hide)] = {
                "validation": valid.tolist(),
                "test": {key: v.tolist() for key, v in rows.items()},
                "expected": expected,
            }
            low = valid[:, -1, 0].max()
            high = valid[:, -2, 0].min()
            print(seed, hide, low, high, flush=True)
            base = prior[str(seed)]
            for limit in [low, (low + high) / 2, high]:
                counts = {
                    key: (
                        [r[0], 0, 0]
                        if r[2] and complete(rows[key], expected, limit)
                        else r
                    )
                    for key, r in base.items()
                }
                m = summarize(counts)
                print(
                    round(limit, 2),
                    sum(complete(v, expected, limit) for v in valid),
                    m["logical_anomalies"],
                    m["combined"]["dice"],
                    m["clean"],
                    flush=True,
                )
    return saved


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    root = Path(sys.argv[1])
    prior = {s: variants["box_both"] for n, s, variants in report() if n == root.name}
    result = run(root, prior)
    with lzma.open("normal_parts_partial_parts.xz", "wt") as f:
        json.dump(result, f, allow_nan=False)
