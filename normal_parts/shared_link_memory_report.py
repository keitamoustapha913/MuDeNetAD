"""Replay independent link mismatch detection against guarded outlines."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_link_memory import Review
from .shared_material_outline import Review as Material
from .shared_palette_refine_report import compare, load_prior, unpack
from .shared_pose_recheck import Review as Anchor
from .shared_pose_recheck import options
from .shared_texture_consistency_report import add


def run(root, archive, seeds=(42, 7)):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    reviews = {
        s: (
            Anchor.learn(train, valid, s),
            Material.learn(train, valid, s),
            Review.learn(train, valid, s),
        )
        for s in seeds
    }
    for seed, (_, _, review) in reviews.items():
        prefix = f"{root.name} {seed}"
        if review is None:
            yield f"{prefix} inactive"
        else:
            yield f"{prefix} validation_mae {review.validation_error:.3f} tolerance {review.tolerance:.3f} mean_limit {review.mean_limit:.3f} novelty {review.novelty:.3f}"
    rows = {s: {} for s in seeds}
    fired = {s: [] for s in seeds}
    changed = {s: 0 for s in seeds}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        key = path.relative_to(root).as_posix()
        shape = image.shape[:2]
        predictions = {}
        for seed, (anchor, material, review) in reviews.items():
            raw = unpack(archive[root.name, seed, key], shape)
            prior = options(anchor, image, raw)["recheck"]
            if material is not None:
                prior = material.options(image, prior)["joint"]
            predictions[seed] = {"prior": prior}
            if review is not None:
                opts = review.options(image, prior)
                predictions[seed].update(opts)
                if review.candidate(image) is not None:
                    fired[seed].append(key)
                changed[seed] += int(
                    not np.array_equal(opts["prior"], opts["independent"])
                )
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
        if reviews[seed][-1] is not None:
            yield (
                f"{prefix} direct {len(fired[seed])} changed {changed[seed]} "
                + " ".join(fired[seed])
            )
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
