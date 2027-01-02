"""Fit one surface detector across products using only healthy color references."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_dense_fusion import fit, practice, predict
from .shared_dense_neighbors import pool, search
from .shared_dense_scale import frame, test_examples
from .shared_dense_transfer import metrics


def collect(root, seed):
    paths = sorted(root.glob("train/good/*.png"))
    train = [read(p) for p in paths[:96]]
    rng = np.random.default_rng(seed + 345)
    edited, masks = zip(*(practice(read(p), rng) for p in paths[96:192]), strict=True)
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    test, truth = test_examples(root)
    features = [
        pool(frame(im, 320)[::2, ::2].astype("f") / 127.5 - 1)
        for im in [*train, *edited, *valid, *test]
    ]
    return (
        np.array(list(search(features, len(train)))),
        np.stack(masks),
        len(valid),
        truth,
    )


def crops(values, masks, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for x, y in zip(values[:80], masks[:80], strict=True):
        h, w = y.shape
        for _ in range(4):
            i, j = rng.integers([0, 0], [h - 31, w - 31])
            xs.append(x[:, i : i + 32, j : j + 32])
            ys.append(y[i : i + 32, j : j + 32])
    return np.stack(xs), np.stack(ys)


def train(groups, seed, exclude=None):
    pairs = [pair for root, pair in groups.items() if root != exclude]
    return fit(*(np.concatenate(v) for v in zip(*pairs, strict=True)), seed, steps=480)


def run(data, seed):
    groups = {root: crops(x, y, seed) for root, (x, y, _, _) in data.items()}
    common = train(groups, seed)
    for root, (x, y, n, truth) in data.items():
        valid = slice(len(y), len(y) + n)
        for method, state in [
            ("shared", common),
            ("excluded", train(groups, seed, root)),
        ]:
            field = predict(state, x)
            half = float(field[valid].max()) / 2
            for name, part, actual in [
                ("practice", slice(80, len(y)), y[80:] >= 0.5),
                ("real", slice(valid.stop, None), truth),
            ]:
                yield f"{root.name} {seed} {method} {name} {metrics(field[part] - half, actual, half)}"


def main(report):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if len({r.resolve() for r in roots}) != len(roots) or len(roots) < 2:
        raise ValueError("Provide at least two distinct product folders")
    for seed in (42, 7):
        for line in report({r: collect(r, seed) for r in roots}, seed):
            print(line, flush=True)


if __name__ == "__main__":
    main(run)
