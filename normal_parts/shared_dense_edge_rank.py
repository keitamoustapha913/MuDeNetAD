"""Calibrate exposed-edge scores by their frequency inside healthy products."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_fray import features, fit, grow, trainset
from .shared_palette_refine_report import load_prior, unpack
from .shared_rimloss import Footprint, background

STARTS = (42, 7, 0, 1, 2, 3, 4, 5, 6, 8, *range(10, 20))


def cutoffs(healthy):
    return np.quantile(healthy, [0.995, 0.999])


def review(old, bg, depth, score, margin, limits):
    if not old.any() or bg[old].mean() < 0.25:
        return old
    return grow(old, bg, depth, score, limits[int(bg[old].mean() > 0.6)], margin)


def dice(mask, truth):
    return 200 * int((mask & truth).sum()) / max(1, int(mask.sum() + truth.sum()))


def prepare(root, fp, archives):
    cases = {}
    priors = {}
    for seed, source in archives:
        prior = load_prior(source)
        masks = []
        for i, p in enumerate(sorted(root.glob("test/*/*.png"))):
            old = unpack(
                prior[root.name, seed, p.relative_to(root).as_posix()], fp.depth.shape
            )
            masks.append(old)
            if not old.any():
                continue
            im = read(p)
            bg = background(im, fp.center, fp.radius)
            if bg[old].mean() >= 0.25 and i not in cases:
                cases[i] = (bg, torch.tensor(features(im)))
        priors[seed] = masks
    return priors, cases


def measure(masks, truth, indices):
    hit = sum(int((masks[i] & truth[i]).sum()) for i in indices)
    total = sum(int(masks[i].sum() + truth[i].sum()) for i in indices)
    return hit, total


@torch.no_grad()
def scores(net, x):
    return net(x).sigmoid().numpy()[..., 0]


def evaluate(root, archives, save_to=None):
    training = sorted(root.glob("train/good/*.png"))
    train = list(map(read, training[:96]))
    valid = list(map(read, sorted(root.glob("validation/good/*.png"))))
    fp = Footprint.learn(train, valid)
    if fp is None:
        raise ValueError("No stable foreground")
    rows = trainset(train + list(map(read, training[96:])), fp)
    interior = torch.tensor(trainset(valid, fp)[0])
    priors, cases = prepare(root, fp, archives)
    test = sorted(root.glob("test/*/*.png"))
    truth = [
        np.zeros_like(fp.depth, bool)
        if p.parent.name == "good"
        else load_mask(root, p.parent.name, p, fp.depth.shape)
        for p in test
    ]
    physical = [
        i
        for i, p in enumerate(test)
        if p.parent.name in ("good", "structural_anomalies")
    ]
    base = {seed: measure(masks, truth, physical) for seed, masks in priors.items()}
    yield f"{root.name} training {len(training)} validation pixels {len(interior)} candidates {len(cases)}"
    for n in (len(train), len(training)):
        for start in STARTS:
            net = fit(rows[:, : n * 512].copy(), start)
            limits = cutoffs(scores(net, interior))
            maps = {i: scores(net, f) for i, (_, f) in cases.items()}
            for seed, prior in priors.items():
                hit, total = base[seed]
                out = list(prior)
                fixed_hit, fixed_total = hit, total
                pair_hit, pair_total = hit, total
                archive = n == len(training) and start == seed
                for i, (bg, _) in cases.items():
                    old = prior[i]
                    out[i] = review(old, bg, fp.depth, maps[i], 3 * fp.limit, limits)
                    if i in physical:
                        extra = out[i] & ~old
                        hit += int((extra & truth[i]).sum())
                        total += int(extra.sum())
                        paired = (
                            review(
                                old, bg, fp.depth, maps[i], 3 * fp.limit, (0.9, 0.98)
                            )
                            & ~old
                        )
                        pair_hit += int((paired & truth[i]).sum())
                        pair_total += int(paired.sum())
                        if old.any() and 0.25 <= bg[old].mean() <= 0.6:
                            fixed = (
                                grow(old, bg, fp.depth, maps[i], 0.9, 3 * fp.limit)
                                & ~old
                            )
                            fixed_hit += int((fixed & truth[i]).sum())
                            fixed_total += int(fixed.sum())
                    if archive and not np.array_equal(old, out[i]):
                        yield f"change {seed} {test[i].relative_to(root)} {dice(old, truth[i]):.3f} {dice(out[i], truth[i]):.3f}"
                yield f"run {n} {seed} {start} limits {limits[0]:.6f} {limits[1]:.6f} fixed {200 * fixed_hit / fixed_total:.5f} rank {200 * hit / total:.5f} overlap {hit} total {total} paired {200 * pair_hit / pair_total:.5f}"
                if archive:
                    for part in (
                        "logical_anomalies",
                        "structural_anomalies",
                        "combined",
                    ):
                        ids = [
                            i
                            for i, p in enumerate(test)
                            if p.parent.name == part
                            or (part == "combined" and p.parent.name != "good")
                        ]
                        a, b = measure(
                            out,
                            truth,
                            ids
                            + [
                                i for i, p in enumerate(test) if p.parent.name == "good"
                            ],
                        )
                        values = [dice(out[i], truth[i]) for i in ids]
                        alarms = sum(
                            int(m.any())
                            for m, p in zip(out, test, strict=True)
                            if p.parent.name == "good"
                        )
                        yield f"archive {seed} {part} hits {np.count_nonzero(values)} alarms {alarms} mean {np.mean(values):.3f} pooled {200 * a / b:.3f}"
                    if save_to is not None:
                        with lzma.open(
                            save_to / f"shared_dense_edge_rank_{seed}.txt.xz", "xt"
                        ) as stream:
                            write_masks(root, seed, out, stream)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    save_to = None
    if args[:1] == ["--save-to"]:
        save_to = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, save_to):
        print(line, flush=True)
