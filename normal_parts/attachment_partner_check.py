"""Measure masked partner recovery after changing the indexing on one support."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import path_palette
from .attachment import examples, spacing, training
from .attachment_partner import Partners, observations


def shifted(groups):
    return [
        (np.roll(p, 1, axis=0), (i + 1) % len(p), color) if k % 2 else (p, i, color)
        for k, (p, i, color) in enumerate(groups)
    ]


def compare(train, valid, seed):
    # Reserve one in five training photos for the acceptance check.
    checks = [row for i, row in enumerate(train) if (i // 2) % 5 == 0]
    train = [row for i, row in enumerate(train) if (i // 2) % 5 != 0]
    original = Partners.fit(train, checks, seed)
    changed = Partners.fit(shifted(train), shifted(checks), seed)
    if original is None or changed is None:
        return None
    normal = list(observations(valid))
    moved = list(observations(shifted(valid)))

    def score(net, rows):
        return sum(net.predict(key) == i for key, i in rows)

    # Break pairing within a layout while preserving the frequency of each site.
    rng = np.random.default_rng(seed)
    broken = train.copy()
    for size in sorted({len(p) for p, _, _ in train}):
        ids = [k for k in range(1, len(train), 2) if len(train[k][0]) == size]
        for k, src in zip(ids, rng.permutation(ids), strict=True):
            broken[k] = train[src]
    return {
        "ends": len(normal),
        "original": score(original, normal),
        "copy_after_shift": sum(key[-1] == i for key, i in moved),
        "frozen_after_shift": score(original, moved),
        "refit_after_shift": score(changed, moved),
        "accept_shuffled": Partners.fit(broken, checks, seed) is not None,
    }


def evaluate(root):
    data = path_palette.normal_data(root)
    if data is None:
        return None
    _, images, _, labels = data
    width = round(float(np.median([p[2] for p in labels["train"]])))
    train, valid = [
        examples(images[k], labels[k], width) for k in ("train", "validation")
    ]
    if not train or not valid:
        return None
    pitch = spacing([s for s, _, _ in train], width)
    if pitch is None:
        return None
    train, valid = training(train, pitch), training(valid, pitch)
    if not train or not valid:
        return None
    return {seed: compare(train, valid, seed) for seed in (42, 7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(evaluate(parser.parse_args().root), allow_nan=False))
