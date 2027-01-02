"""Measure bend completion with and without a learned decision to extend."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_part_bend import Check, dice, examples, loss


def challenge(check, paths, seed):
    bank = [c for p in paths for _, _, c in loss.crops(read(p), check.base.moving)]
    samples = list(examples(check.base, bank, 591))
    if not samples:
        return
    proposals = [loss.proposal(c, z) for _, c, _, z in samples]
    active = check.base.scores(proposals)["joint"] > check.base.limits["joint"]
    results = {kind: {key: [] for key in check.methods[1:]} for kind in ("bend", "gap")}
    for flag, (bent, c, target, z) in zip(active, samples, strict=True):
        masks = check.complete(c, z) if flag else {}
        for key, row in results["bend" if bent else "gap"].items():
            row.append(dice(masks[key], target) if flag else 0.0)
    for kind, group in results.items():
        for key, row in group.items():
            if row:
                print(
                    seed,
                    kind,
                    key,
                    check.level,
                    len(row),
                    np.count_nonzero(row),
                    f"{np.mean(row):.3f}",
                    file=sys.stderr,
                    flush=True,
                )


def run(roots, seed, cache=None, *, audit=None):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        check = Check.learn(images, valid, seed)
        if check is not None:
            challenge(check, sorted(root.glob("train/good/*.png"))[96:], seed)
        return check

    evaluate(
        roots, seed, cache, "shared_overlay_detail", loss.Previous, fit, audit=audit
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
