"""Measure recovery of resized healthy parts and real missed inventory defects."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_dense_miniature as scale
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_silhouette_report import report
from .shared_palette_refine_report import load_prior, unpack


def challenge(valid, template, net, limit, fixed_limit, expanded):
    rng = np.random.default_rng(123)
    for factor in scale.SCALES:
        scores = []
        fixed_hits = 0
        stricter = []
        top_hits = 0
        for im in valid:
            edited, mask, _ = scale.synthetic(im, template, factor, rng)
            fixed_score, fixed_box = scale.best(edited, template)
            overlap = (mask[scale.crop(fixed_box)] & (template > 0)).any()
            top_hits += int(overlap)
            fixed_hits += int(overlap and fixed_score > fixed_limit)
            score, box = scale.small(edited, template)
            row = []
            for _, out in scale.outline(edited, template, box, net):
                overlap = (mask & out).sum()
                row.append(
                    200 * overlap / max(1, mask.sum() + out.sum())
                    if score > limit
                    else 0
                )
            scores.append(row)
            stricter.append(row if score > expanded else [0.0] * len(row))
        values = np.array(scores)
        means = " ".join(f"{value:.3f}" for value in values.mean(0))
        yield f"simulated {factor} of {len(valid)} hits {np.count_nonzero(values[:, 0])} means {means}"
        yield f"fixed {factor} of {len(valid)} hits {fixed_hits}"
        values = np.array(stricter)
        means = " ".join(f"{value:.3f}" for value in values.mean(0))
        yield f"expanded {factor} of {len(valid)} hits {np.count_nonzero(values[:, 0])} means {means} fixed_top {top_hits}"


def gray(p):
    return cv.cvtColor(read(p), cv.COLOR_BGR2GRAY)


def evaluate(root, archives, save_to=None):
    training = sorted(root.glob("train/good/*.png"))[:96]
    valid = list(map(gray, sorted(root.glob("validation/good/*.png"))))
    test = sorted(root.glob("test/*/*.png"))
    template, n = scale.patterns(training)
    train = list(map(gray, training))
    limit = max(scale.small(im, template)[0] for im in train + valid)
    yield f"{root.name} count {n} width {len(template)} limit {limit:.6f}"
    fixed_limit = max(scale.best(im, template)[0] for im in train + valid)
    extra = sorted(root.glob("train/good/*.png"))[len(training) :]
    checks = [scale.small(gray(p), template)[0] for p in extra]
    expanded = max([limit, *checks])
    yield f"{root.name} fixed_limit {fixed_limit:.6f} extra {len(checks)} alarms {sum(s > limit for s in checks)} max {max(checks, default=0):.6f}"
    scans = {}
    for seed, source in archives:
        archive = load_prior(source)
        prior = [
            unpack(
                archive[root.name, seed, p.relative_to(root).as_posix()], train[0].shape
            )
            for p in test
        ]
        net = scale.train(train, template, seed)
        for line in challenge(valid, template, net, limit, fixed_limit, expanded):
            yield f"{root.name} {seed} {line}"
        outputs = {
            name: list(prior)
            for name in ("template", "contrast", "network", "expanded")
        }
        for i, (p, old) in enumerate(zip(test, prior, strict=True)):
            if old.any():
                continue
            if i not in scans:
                scans[i] = scale.small(gray(p), template)
            score, box = scans[i]
            if score <= limit:
                continue
            yield f"{root.name} {seed} candidate {p.relative_to(root)} score {score:.6f} box {box}"
            for name, mask in scale.outline(gray(p), template, box, net):
                outputs[name][i] = mask
                if score > expanded and name == "network":
                    outputs["expanded"][i] = mask
                yield f"{root.name} {seed} area {name} {int(mask.sum())}"
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_miniature_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, outputs["expanded"], stream)
        yield from report(root, seed, test, {"prior": prior, **outputs})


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
