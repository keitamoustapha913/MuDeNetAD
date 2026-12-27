"""Check the shared routing decision using healthy photographs only."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_route import discover_route, original_route, peaks_at
from .site_spacing import count, distances, fit, resolve, score


def same(left, right):
    return left[:2] == right[:2] and np.array_equal(left[2], right[2])


def subsets(net, pop, train, b, expected, size):
    """Compare count stability alone, before the position decision."""
    trials = []
    reference = count(net, train[np.arange(len(train)) % 12 != 0])[0]
    for run in range(50):
        held = b[np.random.default_rng(run).choice(len(b), size, replace=False)]
        agreement = np.mean((held[:, :, 0] > pop.cutoff).sum(1) == pop.count)
        old = pop.count if pop.separation > 1 and agreement >= 0.95 else 0
        raw = count(net, held)[0]
        confirmed = raw if raw == reference else 0
        trials.append([old == expected, raw == expected, confirmed == expected])
    return np.sum(trials, axis=0)


def check(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    before = original_route(train, val)
    live = discover_route(train, val)
    if not same(before, live):
        raise ValueError((root.name, "Live selector differs"))
    pop = live[1]
    a = peaks_at(train, pop.radius)
    sample = a[::12]
    full = peaks_at(val, pop.radius, 22)
    b = full[:, :21]
    print(root.name, before[0], pop, flush=True)
    for seed in (42, 7, 13, 31):
        net = fit(sample[:, :, 0], seed)
        for held in (b, b[::2], b[1::2]):
            if not same(before, resolve(net, pop, a, held)):
                raise ValueError(
                    (root.name, seed, len(held), "Different selector output")
                )
        k, confidence = count(net, b)
        print(seed, k, round(confidence, 5), flush=True)
        for size in (16, 32):
            print(
                "subsets",
                size,
                subsets(
                    net, pop, a, b, pop.count if before[2] is not None else 0, size
                ),
                flush=True,
            )
        if not k:
            continue
        print("site score", score(net, distances(before[2], b[:, :k, 1:])), flush=True)
        for fraction in (0.05, 0.1, 0.2):
            trials = []
            for run in range(10):
                edited = b.copy()
                idx = np.random.default_rng(run).choice(
                    len(b), round(len(b) * fraction), replace=False
                )
                edited[idx, k - 1 :] = full[idx, k:]
                agreement = np.mean((edited[:, :, 0] > pop.cutoff).sum(1) == k)
                out = resolve(net, pop, a, edited)
                trials.append([agreement >= 0.95, same(before, out)])
            print(fraction, np.sum(trials, axis=0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for path in sys.argv[1:]:
        check(Path(path))
