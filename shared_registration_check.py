"""Evaluate shared translation scoring with one collection held out at a time."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import read
from normal_parts.role_camera_check import translate
from shared_registration import Matcher, learn, offsets, signals


def data(root, matcher_type=Matcher):
    paths = sorted((root / "train/good").glob("*.png"))
    profiles = [
        signals(read(paths[i])) for i in np.linspace(0, len(paths) - 1, 48, dtype=int)
    ]
    matcher = matcher_type.from_profiles(profiles)
    train = []
    labels = []
    rng = np.random.default_rng(42)
    for view in profiles:
        delta = rng.integers(-24, 25, 2)
        train.extend(
            matcher.inputs(
                [np.roll(p, d, axis=0) for d, p in zip(delta, view, strict=True)]
            )
        )
        labels.extend(delta + matcher.radius)
    test = []
    shifts = np.array([(0, 0), (12, -12), (-20, 20)])
    for path in sorted((root / "validation/good").glob("*.png")):
        image = read(path)
        test.append([matcher.inputs(signals(translate(image, d))) for d in shifts])
    return np.stack(train), np.array(labels), np.array(test), shifts


def metrics(found, shifts):
    err = abs(found - shifts)
    delta = abs(found[:, 1:] - found[:, :1] - shifts[1:])
    return {
        "absolute_mae": float(err.mean()),
        "relative_mae": float(delta.mean()),
        "within_two": int((delta.max(-1) <= 2).sum()),
        "pairs": int(delta.shape[0] * 2),
    }


def run(roots):
    groups = []
    for root in roots:
        groups.append(data(root))
        print("Prepared", root.name, len(groups[-1][2]), file=sys.stderr, flush=True)
    for i, root in enumerate(roots):
        _, _, test, shifts = groups[i]
        tx, ty = [
            np.concatenate([g[j] for k, g in enumerate(groups) if k != i])
            for j in (0, 1)
        ]
        results = {
            "brightness": metrics(
                test[..., 0].argmax(-1) - test.shape[-2] // 2, shifts
            ),
            "equal": metrics(test.mean(-1).argmax(-1) - test.shape[-2] // 2, shifts),
        }
        for seed in [42, 7]:
            results[str(seed)] = metrics(offsets(learn(tx, ty, seed), test), shifts)
        print(root.name, json.dumps(results), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    run(list(map(Path, sys.argv[1:])))
