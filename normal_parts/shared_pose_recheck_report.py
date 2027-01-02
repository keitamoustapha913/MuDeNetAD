"""Measure component rechecks on known removals and on frozen predictions."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_palette_refine_report import compare, load_prior, unpack
from .shared_pose_recheck import Review, aligned, options
from .shared_texture_consistency_report import add
from .shared_variants import register


def challenge(review, valid, seed):
    """Hide one learned part and simulate an error in the original registration."""
    rng = np.random.default_rng(seed + 1000)
    placement = review.placements
    for image in valid:
        x, _ = register(image)
        for a, b, w, h in placement.boxes:
            target = np.zeros(x.shape[:2], bool)
            target[b : b + h, a : a + w] = True
            edited = x.copy()
            edited[target] = rng.uniform(0, 128, 3)
            delta = rng.integers(-12, 13, 2)
            displaced = np.roll(edited, delta, (0, 1))
            prior = placement.registered(displaced, delta, np.zeros_like(target))[
                "placed"
            ]
            predicted = aligned(review, displaced, delta, prior)
            yield {
                name: 200 * (target & mask).sum() / (target.sum() + mask.sum())
                for name, mask in predicted.items()
            }


def run(root, archive, seeds=(42, 7)):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    reviews = {s: Review.learn(train, valid, s) for s in seeds}
    for seed, review in reviews.items():
        prefix = f"{root.name} {seed}"
        if review is None:
            yield f"{prefix} inactive"
        else:
            trials = list(challenge(review, valid, seed))
            for method in trials[0]:
                scores = np.array([row[method] for row in trials])
                prior = np.array([row["moved"] for row in trials])
                yield f"{prefix} edits {method} {len(scores)} {scores.mean():.3f} {(scores > prior).sum()} {(scores < prior).sum()} {(scores == 0).sum()}"
    rows = {s: {} for s in seeds}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        key = path.relative_to(root).as_posix()
        shape = image.shape[:2]
        predictions = {}
        for seed, review in reviews.items():
            raw = unpack(archive[root.name, seed, key], shape)
            opts = options(review, image, raw)
            predictions[seed] = {
                "prior": opts["moved"],
                "recheck": opts["recheck"],
                "subset": opts["subset"],
            }
        label = path.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        for seed, opts in predictions.items():
            add(rows[seed], label, truth, opts)
    for seed in seeds:
        prefix = f"{root.name} {seed}"
        yield from compare(prefix, rows[seed])
        for method, group in rows[seed].items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "logical_anomalies"
                ]
            )
            yield f"{prefix} logical_mean {method} {avg:.3f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    prior = load_prior("shared_palette_prior.txt.xz")
    for root in map(Path, sys.argv[1:]):
        for line in run(root, prior):
            print(line, flush=True)
