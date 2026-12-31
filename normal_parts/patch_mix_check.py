"""Measure learned inventories and calibrated substitutions on healthy image patches."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import mobile_counts as mobile
from .inventory_mix_check import assemble


def challenge(train, validation):
    k = train.shape[1]
    teacher = mobile.train_types(train, k, 2, 42)

    def draw(pool, counts, size):
        return torch.from_numpy(
            assemble(pool.numpy(), teacher(pool).argmax(2), counts, rng, size)
        )

    calibration, evaluation = validation.chunk(2)
    for pair in [(1, 3), (3, 1), (2, 3), (1, 2), (2, 2)]:
        rng = np.random.default_rng(2026)
        a = draw(train, pair, len(train))
        c = draw(calibration, pair, len(calibration))
        healthy = draw(evaluation, pair, 100)
        changed = draw(evaluation, (pair[0] + 1, pair[1] - 1), 100)
        for seed in [42, 7]:
            fit = mobile.fit_types(a, c, sum(pair), seed)
            if fit is None:
                yield pair, seed, None
                continue
            scores, expected, model, p, _ = fit

            def values(rows, expected=expected):
                return np.array([mobile.penalty(row, expected) for row in rows])

            cutoff = 2 * values(np.concatenate([p, model(a)])).max()
            yield (
                pair,
                seed,
                [
                    scores,
                    expected,
                    int((values(model(healthy)) <= cutoff).sum()),
                    int((values(model(changed)) > cutoff).sum()),
                ],
            )


def extract(root):
    def load(folder):
        return np.stack([mobile.gray(p) for p in sorted((root / folder).glob("*.png"))])

    train, held = load("train/good"), load("validation/good")
    spec = mobile.discover(train[:64])
    if spec[0] < 0.6 or spec[3] != 6 or spec[4] % 2:
        raise ValueError(
            "This simulation requires a balanced source at native detector scale"
        )
    detector = mobile.train_detector(train, spec, 42)
    return [
        mobile.patches(q, mobile.scan(detector, q, spec[3]))[:, : spec[4]]
        for q in (train, held)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for record in challenge(*extract(args.root)):
        print(json.dumps(record), flush=True)
