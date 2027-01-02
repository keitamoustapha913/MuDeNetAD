"""Replay color refinement on frozen predictions from the five-product inspector."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_local_palette import fit
from .shared_palette_refine import calibrate, candidates, variants
from .shared_texture_consistency_report import add, summary


def load_prior(path):
    masks = {}
    with lzma.open(path, "rt") as stream:
        for line in stream:
            product, seed, key, raw = line.split()
            index = (product, int(seed), key)
            if index in masks:
                raise ValueError(f"Duplicate prior {index}")
            masks[index] = np.frombuffer(bytes.fromhex(raw), dtype="B")
    return masks


def unpack(packed, shape):
    size = int(np.prod(shape))
    if len(packed) != (size + 7) // 8:
        raise ValueError("Prediction size differs from evaluation grid")
    return np.unpackbits(packed, count=size).reshape(shape) > 0


def compare(prefix, rows):
    yield from summary(prefix, rows)
    for name, data in rows.items():
        if name == "prior":
            continue
        changes = []
        for kind in ("logical_anomalies", "structural_anomalies"):
            delta = [
                2 * v / (a + w) - 2 * h / (a + p)
                for (label, a, h, p), (_, _, v, w) in zip(
                    rows["prior"], data, strict=True
                )
                if label == kind
            ]
            changes.extend(
                (sum(bool(x > 0) for x in delta), sum(bool(x < 0) for x in delta))
            )
        yield f"{prefix} change {name} " + " ".join(map(str, changes))


def run(root, archive, seeds=(42, 7)):
    train = sorted(root.glob("train/good/*.png"))
    if len(train) < 144:
        raise ValueError("Expected 144 healthy training photos")
    valid = sorted(root.glob("validation/good/*.png"))
    model = fit([read(p) for p in train[:96]], (read(p) for p in valid), seeds)
    levels = calibrate(model[0], model[2], [read(p) for p in train[96:144]])
    rows = {seed: {} for seed in seeds}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        key = path.relative_to(root).as_posix()
        shape = image.shape[:2]
        predictions = {
            seed: variants(unpack(archive[root.name, seed, key], shape), *masks)
            for seed, masks in candidates(image, *model, levels)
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
        yield f"{prefix} cutoff {levels[seed]:.5f}"
        yield from compare(prefix, rows[seed])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    prior = load_prior("shared_palette_prior.txt.xz")
    for root in map(Path, sys.argv[1:]):
        for line in run(root, prior):
            print(line, flush=True)
