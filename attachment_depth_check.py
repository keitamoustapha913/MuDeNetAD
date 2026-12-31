"""Audit link row preference and missing partner masks independently."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from attachment_depth import Depth, extent, profiles
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count


def check(root, train, seed):
    learned = Depth.fit(train, seed)
    if learned is None:
        return None
    valid = load_normals(root / "validation/good")
    if any(learned.options(im) for im in valid):
        raise ValueError("Healthy validation trigger")
    held = profiles(valid, learned.model)
    scores = learned.rank(held)
    rng = np.random.default_rng(seed)
    offsets = np.array([s[2] for s in held])
    null = []
    left, right = [round(f * len(scores)) for f in learned.interval]
    for _ in range(50):
        shifted = [
            (im, h, row)
            for (im, h, _), row in zip(held, rng.permutation(offsets), strict=True)
        ]
        null.append(float(learned.rank(shifted)[left:right].mean()))
    paths = sorted((root / "test").glob("*/*.png"))
    proposals = {}
    for path in paths:
        im = read(path)
        options = learned.options(im)
        if options:
            group = path.parent.name
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            proposals[group + "/" + path.stem] = {
                name: count(mask, truth) for name, mask in options.items()
            }
    return {
        "interval": learned.interval,
        "training_scores": learned.scores.tolist(),
        "held_bodies": len(held),
        "held_interval": extent(scores),
        "held_scores": scores.tolist(),
        "preference": float(scores[left:right].mean()),
        "shuffled_mean": np.mean(null),
        "shuffled_max": max(null),
        "tested": len(paths),
        "proposals": proposals,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        train = load_normals(root / "train/good")
        for seed in (42, 7):
            print(
                json.dumps(
                    [root.name, seed, check(root, train, seed)], allow_nan=False
                ),
                flush=True,
            )
        del train
