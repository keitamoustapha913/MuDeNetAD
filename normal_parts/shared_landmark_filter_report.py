"""Compare landmark alarms on real examples and withheld healthy crops."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_center_heatmap import Inspector
from .shared_contact_path_report import evaluate
from .shared_landmark_filter import Comparison, locate, old


def challenge(check, paths, seed):
    rng = np.random.default_rng(seed + 1000)
    y, x = np.ogrid[:80, :80]
    totals = np.zeros((2, 2), int)
    n = 0
    for path in paths:
        for role, crops in old.groups(read(path), check.reference.parts):
            if role not in check.models:
                continue
            model = check.models[role]
            for *_, c in crops:
                p = old.detect(c)[0] + rng.integers(-4, 5, 2)
                radius = rng.uniform(3, 9)
                spot = (y - p[0]) ** 2 + (x - p[1]) ** 2 <= radius**2
                edited = (c * (1 - spot[..., None] * rng.uniform(0.2, 0.8))).astype("B")
                for i, item in enumerate((c, edited)):
                    for j, (center, v), limit in [
                        (0, old.detect(item), model.reference.floor),
                        (1, locate(item, model.kernel), model.floor),
                    ]:
                        totals[i, j] += v < limit and (not i or spot[tuple(center)])
                n += 1
    print(seed, "challenge", n, *totals.ravel(), file=sys.stderr, flush=True)


def run(roots, seed, cache=None, *, audit=None):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        check = Comparison.learn(images, valid, seed)
        if check is not None:
            challenge(check, sorted(root.glob("train/good/*.png"))[96:], seed)
        return check

    evaluate(roots, seed, cache, "shared_center_heatmap", Inspector, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
