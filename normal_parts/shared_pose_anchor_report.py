"""Measure pose correction on frozen predictions from the five-product inspector."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_palette_refine_report import compare, load_prior, unpack
from .shared_pose_anchor import Review, batch, hide, positions
from .shared_texture_consistency_report import add


@torch.random.fork_rng(devices=[])
def challenge(review, valid, seed):
    torch.manual_seed(seed + 100)
    x = batch(valid)
    rng = np.random.default_rng(seed + 100)
    shifts = rng.integers(-12, 13, size=(len(x), 2))
    edited = hide(x, review.placements.boxes)
    moved = torch.stack(
        [
            torch.roll(im, tuple(d.tolist()), (-2, -1))
            for im, d in zip(edited, shifts, strict=True)
        ]
    )
    delta = positions(review.net, review.reference, moved) - shifts[:, None, :]
    return np.abs(delta).max(2).mean(0)


def run(root, archive, seeds=(42, 7)):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    reviews = {s: Review.learn(train, valid, s) for s in seeds}
    for seed, review in reviews.items():
        prefix = f"{root.name} {seed}"
        if review is None:
            yield f"{prefix} inactive"
        else:
            errors = challenge(review, valid, seed)
            yield f"{prefix} limits {review.limits[0]} {review.limits[1]} challenge {errors[0]:.3f} {errors[1]:.3f}"
    rows = {s: {} for s in seeds}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        key = path.relative_to(root).as_posix()
        shape = image.shape[:2]
        label = path.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        for seed, review in reviews.items():
            prior = unpack(archive[root.name, seed, key], shape)
            opts = {"prior": prior}
            if review is not None:
                opts.update(review.options(image, prior))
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
