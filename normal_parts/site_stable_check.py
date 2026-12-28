"""Compare center supervision across OpenCV optimization settings."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .extent_mass_results import read as archive
from .five_product_audit import metrics
from .site_beacon import crops
from .site_rebase import Layout, groups, shared
from .site_rebase_check import views
from .site_route import peaks_at
from .site_stable import canonical, targets


def comparison(train, pop, reference):
    previous = cv.useOptimized()
    try:
        cv.setUseOptimized(True)
        raw = peaks_at(train, pop.radius, pop.count)[:, :, 1:]
        cv.setUseOptimized(False)
        other = peaks_at(train, pop.radius, pop.count)[:, :, 1:]
        alternate = targets(train, pop)
    finally:
        cv.setUseOptimized(previous)
    for name, p, q in [
        ("rank", raw, other),
        ("order", canonical(raw), canonical(other)),
        ("stable", reference, alternate),
    ]:
        print(name, "different sets", int(np.any(p != q, (1, 2)).sum()), flush=True)
        for seed in (42, 7):
            a, b = [crops(train, x, pop.radius, seed) for x in (p, q)]
            print(
                seed,
                [int((x != y).any((1, 2)).sum()) for x, y in zip(a, b, strict=True)],
                flush=True,
            )
    if not np.array_equal(reference, alternate):
        raise ValueError("Center targets changed with OpenCV optimizations")


def collect(roots):
    collections = (
        (
            root,
            load_normals(root / "train/good"),
            load_normals(root / "validation/good"),
        )
        for root in roots
    )
    if not cv.useOptimized():
        raise ValueError("Start this comparison with OpenCV optimizations enabled")
    sets = list(groups(collections, stable=True))
    for root, train, pop, _, reference, mode in sets:
        print(root.name, mode, flush=True)
        comparison(train, pop, reference)
    results = {}
    for seed in (42, 7):
        net = shared(sets, seed)
        for root, train, pop, sites, _, mode in sets:
            if mode != "stationary":
                continue
            model = Layout.learn(train, pop, sites, net, seed)
            records = {"native": {}, "moved": {}}
            for view, key, image, truth in views(root):
                mask = model.predict(image)
                records[view][key] = [
                    int(truth.sum()),
                    int((mask & truth).sum()),
                    int(mask.sum()),
                ]
            for label, rows in records.items():
                print(
                    seed,
                    label,
                    metrics(
                        [
                            (k.split("/")[0], v)
                            for k, v in rows.items()
                            if not k.startswith("structural")
                        ],
                        80,
                    ),
                    flush=True,
                )
            results.setdefault(root.name, {})[str(seed)] = records
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_stable"):
        raise ValueError("Different learned center results")
