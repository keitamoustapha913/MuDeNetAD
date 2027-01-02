"""Compare paired training orders on real products and held-out examples."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_fissure_order import Study, cut, examples
from .shared_landmark_filter import Inspector


def challenge(study, paths, seed):
    bank = cut.collect((read(p) for p in paths), study.parts)
    rows = {key: [] for key in (*study.controls, "learned")}
    for role, truth, clean, edited in examples(
        study.nets, {r: row for r, row in bank.items() if r in study.mean}, 815
    ):
        alarms = dict(study.patches(role, clean, 80))
        for name, patch in study.patches(role, edited, 80):
            predicted = patch if patch is not None else np.zeros_like(truth)
            count = (predicted & truth).sum()
            rows[name].append(
                (
                    alarms[name] is not None and alarms[name].any(),
                    count > 0,
                    200 * count / (truth.sum() + predicted.sum()),
                )
            )
    for key, records in rows.items():
        if records:
            clean, hits, dice = zip(*records, strict=True)
            print(
                seed,
                "challenge",
                key,
                len(records),
                sum(clean),
                sum(hits),
                f"{np.mean(dice):.3f}",
                file=sys.stderr,
                flush=True,
            )


def run(roots, seed, cache=None, *, audit=None):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        study = Study.learn(images, valid, seed)
        if study is not None:
            challenge(study, sorted(root.glob("train/good/*.png"))[96:], seed)
        return study

    evaluate(roots, seed, cache, "shared_landmark_filter", Inspector, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
