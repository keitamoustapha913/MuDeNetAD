"""Vary only edge classifier initialization and batch order on frozen outlines."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_fray import fit, grow, predict, trainset
from .shared_palette_refine_report import load_prior, unpack
from .shared_rimloss import Footprint, background


def evaluate(root, archives):
    train = list(map(read, sorted(root.glob("train/good/*.png"))[:96]))
    valid = list(map(read, sorted(root.glob("validation/good/*.png"))))
    fp = Footprint.learn(train, valid)
    rows = trainset(train, fp)
    cases = {}
    totals = {}
    for seed, source in archives:
        prior = load_prior(source)
        hit = total = 0
        for p in sorted(root.glob("test/structural_anomalies/*.png")):
            old = unpack(
                prior[root.name, seed, p.relative_to(root).as_posix()], fp.depth.shape
            )
            truth = load_mask(root, p.parent.name, p, old.shape)
            hit += int((old & truth).sum())
            total += int(old.sum() + truth.sum())
            if old.any():
                im = read(p)
                bg = background(im, fp.center, fp.radius)
                if 0.25 <= bg[old].mean() <= 0.6:
                    cases.setdefault(p, []).append((seed, old, truth, bg))
        totals[seed] = (hit, total)
    for start in [42, 7, 0, 1, 2, 3, 4, 5, 6, 8]:
        net = fit(rows, start)
        scores = totals.copy()
        for p, items in cases.items():
            score = predict(net, read(p))
            for seed, old, truth, bg in items:
                extra = grow(old, bg, fp.depth, score, 0.9, 3 * fp.limit) & ~old
                hit, total = scores[seed]
                scores[seed] = (
                    hit + int((extra & truth).sum()),
                    total + int(extra.sum()),
                )
        for seed, (hit, total) in scores.items():
            yield f"{seed} {start} {hit} {total} {200 * hit / total:.4f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    for row in evaluate(
        Path(sys.argv[1]),
        [(int(s), p) for s, p in zip(args[::2], args[1::2], strict=True)],
    ):
        print(row, flush=True)
