"""Test unordered crop matching without supplying the number of part types."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS, metrics
from .peak_set import discover, observe, outline, support
from .site_correspond import compare, embed, fit, patches


def gather(paths, pop):
    rows = []
    for path in paths:
        im = read(path)
        peaks, features = observe(im, pop)
        rows.append(
            (
                peaks,
                features[: pop.count],
                patches(im, peaks[: pop.count, 1:], 2 * pop.radius),
            )
        )
    return tuple(map(np.stack, zip(*rows, strict=True)))


def check(root):
    paths = sorted(root.glob("train/good/*.png"))
    pop = discover([read(q) for q in paths[::12]])
    print(root.name, pop, flush=True)
    if pop.separation <= 1:
        return
    k = pop.count
    a, x, u = gather(paths, pop)
    b, y, v = gather(sorted(root.glob("validation/good/*.png")), pop)
    if np.mean((b[..., 0] > pop.cutoff).sum(1) == k) < 0.95:
        return
    test = sorted(root.glob("test/*/*.png"))
    c, z, w = gather(test, pop)
    shape = read(paths[0]).shape[:2]
    region = support(shape, a[:, :k, 1:], 2 * pop.radius)
    active = c[..., 0] > pop.cutoff
    equal = active.sum(1) == k
    good = np.array([p.parent.name == "good" for p in test])
    logical = np.array([p.parent.name == "logical_anomalies" for p in test])
    truth = np.stack(
        [
            load_mask(root, p.parent.name, p, shape)
            if p.parent.name != "good"
            else np.zeros(shape, bool)
            for p in test
        ]
    )
    base = np.stack(
        [outline(pop, region, r, s) for r, s in zip(c, active, strict=True)]
    )

    def report(flag):
        m = base.copy()
        m[flag & equal] = region
        rows = [
            (p.parent.name, (int(t.sum()), int((t & pred).sum()), int(pred.sum())))
            for p, t, pred in zip(test, truth, m, strict=True)
        ]
        return np.round(
            metrics([row for row in rows if row[0] != "structural_anomalies"], 80)[:4],
            3,
        ).tolist()

    print("count", report(np.zeros(len(c), bool)), flush=True)

    def evaluate(label, train, val, query):
        bank = train[:: max(1, len(train) // 64)][:64]
        mixed = val.reshape(-1, val.shape[-1])[
            np.random.default_rng(42).permutation(len(val) * k)
        ].reshape(val.shape)
        normal = compare(bank, val)
        limit = normal.max(0)
        stress = compare(bank, mixed)
        found = compare(bank, query) > limit
        print(
            root.name,
            label,
            "regrouped",
            np.round((stress > limit).mean(0), 3),
            "logical",
            found[equal & logical].sum(0),
            "healthy",
            found[equal & good].sum(0),
            "dice",
            *[report(f) for f in found.T],
            flush=True,
        )

    evaluate("radial", x, y, z)
    evaluate("pixels", *[mat.reshape(len(mat), k, -1) for mat in (u, v, w)])
    for seed in (42, 7):
        for shuffle in (False, True):
            net = fit(u, seed, shuffle)
            evaluate((seed, shuffle), *[embed(net, mat) for mat in (u, v, w)])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if len(roots) != 5 or {r.name for r in roots} != COUNTS.keys():
        raise ValueError("Supply the five collections")
    for root in roots:
        check(root)
