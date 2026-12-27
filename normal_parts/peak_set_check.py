"""Evaluate the same unsupervised inventory search on all five products."""

import json
import lzma
import sys
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS
from .peak_set import analyze, discover, observe, outline, presence, support


def collect(paths, pop):
    return [
        np.stack(column)
        for column in zip(*(observe(read(p), pop) for p in paths), strict=True)
    ]


def check(root):
    train = sorted(root.glob("train/good/*.png"))
    val = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    pop = discover([read(q) for q in train[::12]])
    info = asdict(pop)
    if pop.separation <= 1:
        return info, {}
    k = pop.count
    a, x = collect(train, pop)
    b, y = collect(val, pop)
    c, z = collect(test, pop)
    info["validation"] = float(np.mean((b[..., 0] > pop.cutoff).sum(1) == k))
    shape = read(train[0]).shape[:2]
    region = support(shape, a[:, :k, 1:], 2 * pop.radius)
    models = {}
    detections = {}
    for seed in (42, 7):
        network = presence(x, k, seed)
        with torch.no_grad():
            detections[str(seed)] = network(torch.from_numpy(z)).squeeze(-1).numpy() > 0
            valid = network(torch.from_numpy(y)).squeeze(-1).numpy() > 0
        info["presence" + str(seed)] = float(np.mean(valid.sum(1) == k))
    low, high = np.int32([a[:, :k, 1:].min((0, 1)), a[:, :k, 1:].max((0, 1))])
    rectangle = np.zeros(shape, "uint8")
    cv.rectangle(
        rectangle, tuple(low - 2 * pop.radius), tuple(high + 2 * pop.radius), 1, -1
    )
    results = {}
    for seed in (42, 7):
        for shuffled in (False, True):
            mode = ("shuffle" if shuffled else "learn") + str(seed)
            net, expected, agree = analyze(x[:, :k], y[:, :k], seed, shuffled)
            info[mode] = [expected, agree]
            models[mode] = (
                expected,
                net(torch.from_numpy(z)).squeeze(-1).detach().numpy() > 0,
            )
    for i, path in enumerate(test):
        key = path.parent.name + "/" + path.stem
        truth = (
            load_mask(root, path.parent.name, path, shape)
            if path.parent.name != "good"
            else np.zeros(shape, bool)
        )
        count = int((c[i, :, 0] > pop.cutoff).sum())

        active = c[i, :, 0] > pop.cutoff
        masks = {"count": outline(pop, region, c[i], active)}
        for mode, (expected, labels) in models.items():
            masks[mode] = outline(pop, region, c[i], active, labels[i], expected)
            if mode.startswith("learn"):
                seed = mode[5:]
                masks["both" + seed] = outline(
                    pop, region, c[i], active, labels[i], expected, True
                )
                valid = detections[seed][i]
                masks["presence" + seed] = outline(
                    pop, region, c[i], valid, labels[i], expected, True
                )
                masks["bounds" + seed] = outline(
                    pop, rectangle, c[i], valid, labels[i], expected, True
                )
        maps = {
            name: [int(truth.sum()), int((truth & mask).sum()), int(mask.sum())]
            for name, mask in masks.items()
        }
        results[key] = [count, maps]
    return info, results


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    data = {}
    for root in roots:
        info, rows = check(root)
        data[root.name] = [info, rows]
        print(root.name, info, flush=True)
    with lzma.open("normal_parts_peak_set_full.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
