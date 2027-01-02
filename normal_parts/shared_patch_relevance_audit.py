"""Resample complete healthy photos to check stability of the fine-scale decision."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_patch_relevance as study


def paired_errors(ref, samples):
    rows = []
    basis = np.eye(len(ref.prototypes), dtype="f")
    for _, _, ids, chroma, _ in samples:
        means = ref.normal[0][0], ref.select(ids, chroma)[0][0]
        observed = basis[ids]
        rows.append([np.square(mu - observed).sum() for mu in means])
    return np.asarray(rows)


def resample(rows, seed=42, draws=10000):
    """Keep the two predictions on each photo together throughout resampling."""
    if len(rows) == 0 or rows.shape[1:] != (2,):
        raise ValueError("Expected paired errors per healthy photo")
    ids = np.random.default_rng(seed).integers(len(rows), size=(draws, len(rows)))
    a, b = rows[ids].sum(1).T
    if np.any(a == 0):
        raise ValueError("Relative improvement undefined for zero baseline error")
    gains = 1 - b / a
    lower, upper = np.quantile(gains, [0.025, 0.975])
    return 1 - rows[:, 1].sum() / rows[:, 0].sum(), lower, upper, (gains > 0).mean()


def run(root):
    paths = sorted(root.glob("train/good/*.png"))
    if len(paths) < 288:
        raise ValueError("Expected 288 healthy training photos")
    ref = study.m.Material.learn(
        [study.m.describe(study.m.read(p)) for p in paths[:192]]
    )
    if not ref.groups:
        yield f"{root.name} no_variants"
        return
    for split in ("train/good", "validation/good"):
        errors = paired_errors(ref, study.observations(root, ref, split))
        gain, low, high, positive = resample(errors)
        yield f"{root.name} {split} photos {len(errors)} gain {gain:.6f} lower {low:.6f} upper {high:.6f} positive {positive:.4f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for path in map(Path, sys.argv[1:]):
        for line in run(path):
            print(line, flush=True)
