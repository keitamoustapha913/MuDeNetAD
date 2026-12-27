"""Check count and site decisions using only healthy data and controlled peak edits."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_spacing
from .data import load_normals
from .site_recount import Recount, probabilities
from .site_route import discover_route, original_route, peaks_at
from .site_spacing_check import same


def changed(rows, k, kind):
    out = rows.copy()
    if kind == "drop":
        out[:, k - 1 : -1] = rows[:, k:]
    else:
        out[:, k:] = rows[:, k - 1 : -1]
    return out


def check(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    before = original_route(train, val)
    if not same(before, discover_route(train, val)):
        raise ValueError((root.name, "changed route"))
    pop = before[1]
    a, b = [peaks_at(images, pop.radius, 23) for images in (train, val)]
    print(root.name, before[0], flush=True)
    for seed in (42, 7, 13, 31):
        model = Recount.learn(a, seed)
        for x in (b, b[::2], b[1::2]):
            if not same(before, model.resolve(pop, a, x)):
                raise ValueError((root.name, seed, len(x)))
        stable = [
            sum(
                model.supports(
                    b[np.random.default_rng(i).choice(len(b), n, replace=False)]
                )
                == (before[2] is not None)
                for i in range(50)
            )
            for n in (16, 32)
        ]
        print(seed, model.k, stable, flush=True)
        if not model.k:
            continue
        for label, kind in enumerate(("clean", "drop", "extra")):
            edited = changed(b, model.k, kind) if label else b
            pred = probabilities(model.model, edited[:, :, 0]).argmax(1)
            print(kind, int((pred == label).sum()), len(pred), flush=True)
            if not label:
                continue
            outcomes = []
            for fraction in (0.1, 0.2, 0.3, 1.0):
                trials = []
                for run in range(10 if fraction < 1 else 1):
                    x = b.copy()
                    idx = np.random.default_rng(run).choice(
                        len(x), round(fraction * len(x)), replace=False
                    )
                    x[idx] = edited[idx]
                    previous = site_spacing.resolve(
                        model.spacing, pop, a[:, :21], x[:, :21]
                    )
                    current = model.resolve(pop, a, x)
                    trials.append([same(before, previous), same(before, current)])
                outcomes.append(np.sum(trials, axis=0).tolist())
            print(kind, outcomes, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in sys.argv[1:]:
        check(Path(p))
