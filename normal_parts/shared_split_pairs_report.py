"""Audit pair decisions on real photos and fresh artificial cuts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_split_pairs import (
    PairExperiment,
    PairReview,
    examples,
    healthy_pairs,
    observations,
    slit,
)
from .shared_surface_shading import collect, parts_for, response
from .shared_surface_shading_report import evaluate


def transfer_rows(net, sources, seed):
    rng = np.random.default_rng(seed + 33)
    rows = []
    for group in sources:
        for image in group[:96]:
            h, w = image.shape[:2]
            y, x = rng.integers(h - 79), rng.integers(w - 79)
            patch = image[y : y + 80, x : x + 80]
            first, a = slit(patch, rng)
            second, b = slit(first, rng)
            rows.extend([(first, a), (second, np.maximum(a, b))])
    return list(observations(net, rows))


def challenge(review, valid, seed):
    held = collect(valid, review.parts)
    for offset in (17, 113):
        for twice in (False, True):
            rng = np.random.default_rng(seed + offset)
            rows = []
            for role, bank in held.items():
                if not bank or role not in review.thresholds:
                    continue
                ims, targets = zip(*examples(bank, rng, twice), strict=True)
                for im, y, z in zip(
                    ims, targets, response(review.net, ims), strict=True
                ):
                    out = np.zeros((len(review.modes), *y.shape), bool)
                    for m, flags in review.decisions(role, im, z):
                        out[list(flags)] |= (
                            cv.resize(m.astype("f"), y.shape[::-1]) > 0.5
                        )
                    rows.append(
                        200 * (out * y).sum((1, 2)) / (out.sum((1, 2)) + y.sum())
                    )
            if rows:
                for gate, x in zip(review.modes, np.stack(rows).T, strict=True):
                    yield f"{seed} {offset} {1 + int(twice)} {gate} {len(x)} {np.count_nonzero(x)} {x.mean():.3f}"


def baseline(seed, root):
    return next(
        " ".join(row[4:])
        for row in (
            line.split()
            for line in Path(f"shared_surface_shapes_{seed}.txt")
            .read_text()
            .splitlines()
        )
        if row[:4] == ["split", str(seed), root.name, "prior"]
    )


def report(root, seed, review, transfer, valid, predict):
    for name, obj in [("local", review), ("transfer", transfer)]:
        if obj is None:
            continue
        for line in evaluate(root, seed, obj, predict, baseline(seed, root)):
            yield f"{name} {line}"
        for line in challenge(obj, valid, seed):
            yield f"{name} {line}"


def run(seed, roots):
    if len(roots) != 5 or len(set(roots)) != 5:
        raise ValueError("Provide five distinct roots in evaluation order")
    paths = [sorted(root.glob("train/good/*.png")) for root in roots]
    originals = [np.stack([read(p) for p in paths_i[:96]]) for paths_i in paths]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        if not parts_for(originals[j], valid, seed):
            continue
        sources = [b for i, b in enumerate(originals) if i != j]
        obj = PairExperiment.learn(
            sources, originals[j], valid, seed, extra=map(read, paths[j][96:])
        )
        if obj.review is None:
            continue
        base = obj.base.review
        healthy = collect(
            (read(p) for p in paths[j] + sorted(root.glob("validation/good/*.png"))),
            base.parts,
        )
        transfer = PairReview.from_rows(
            base,
            transfer_rows(base.net, sources, seed),
            list(healthy_pairs(base.net, healthy)),
            seed,
        )
        cache = {
            p: obj.base.base.predict(read(p)) for p in sorted(root.glob("test/*/*.png"))
        }
        yield from report(
            root, seed, obj.review, transfer, valid, lambda p, _, cache=cache: cache[p]
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(int(sys.argv[1]), list(map(Path, sys.argv[2:]))):
        print(line, flush=True)
