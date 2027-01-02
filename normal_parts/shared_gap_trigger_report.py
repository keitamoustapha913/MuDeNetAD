"""Measure learned gap alarms on real products and held-out simulated inserts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_gap import fields
from .shared_gap_extent import edit
from .shared_gap_trigger import Detector
from .shared_loose_patch import Inspector


def baseline_limit(ref, images, valid):
    """Apply the same safety margin to the strongest single-scale response."""
    peaks = np.array(
        [
            (fields(im, ref.zone)[0] / ref.limits[:, None, None]).max()
            for im in [*images, *valid]
        ]
    )
    return peaks.max() + peaks.std()


def challenge(trigger, paths, seed, limit):
    ref = trigger.reference
    rng = np.random.default_rng(seed + 123)
    clean = []
    hits = []

    def decisions(signals):
        ratio = signals / ref.limits[:, None, None]
        high = ratio > 1
        return high.all(0), high.any(0), *trigger.masks(signals), ratio.max(0) > limit

    for path in paths:
        im = read(path)
        signals, gap, _ = fields(im, ref.zone)

        clean.append([m.any() for m in decisions(signals)])
        pair = edit(im, gap, ref.radius, rng)
        if pair is None:
            continue
        altered, truth = pair
        new, _, _ = fields(altered, ref.zone)
        hits.append([(m & truth).any() for m in decisions(new)])
    for name, rows in [("clean", clean), ("edited", hits)]:
        print(
            seed,
            name,
            len(rows),
            *np.sum(rows, axis=0, dtype=int) if rows else [0] * 5,
            flush=True,
        )


def run(roots, seed, cache=None):
    roots_by_order = iter(roots)

    def fit(images, valid, seed):
        root = next(roots_by_order)
        detector = Detector.learn(images, valid, seed)
        if detector is not None:
            held = sorted(root.glob("train/good/*.png"))[96:]
            for _, trigger in detector.pairs:
                if trigger is not None:
                    challenge(
                        trigger,
                        held,
                        seed,
                        baseline_limit(trigger.reference, images, valid),
                    )
        return detector

    evaluate(roots, seed, cache, "shared_loose_patch", Inspector, fit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
