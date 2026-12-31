"""Reassemble whole part descriptors into unequal inventories without defect labels."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .mobile_balance import features, fit_identity, identity, learn_mix, radial_samples


def assemble(pool, labels, counts, rng, size):
    parts = np.concatenate(
        [
            rng.choice(pool[labels == v], size=(size, n), axis=0)
            for v, n in enumerate(counts)
        ],
        axis=1,
    )
    order = rng.random(parts.shape[:2]).argsort(1)
    return parts[np.arange(size)[:, None], order]


def challenge(train, validation, seeds=(42, 7)):
    # The old fit supplies approximate identities to the simulator alone.
    teacher = fit_identity(train, 42)

    def draw(pool, counts, size):
        return assemble(pool, identity(teacher, pool) > 0, counts, rng, size)

    calibration, evaluation = np.array_split(validation, 2)
    result = {}
    for pair in [(1, 3), (3, 1), (2, 3), (1, 2), (2, 2)]:
        rng = np.random.default_rng(2026)
        a = draw(train, pair, len(train))
        c = draw(calibration, pair, len(calibration))
        healthy = draw(evaluation, pair, 100)
        changed = draw(evaluation, (pair[0] + 1, pair[1] - 1), 100)
        scores = {}
        for seed in seeds:
            baseline = None
            if a.shape[1] % 2 == 0:
                old = fit_identity(a, seed)
                baseline = int(((identity(old, c) > 0).sum(1) == a.shape[1] // 2).sum())
            scores[seed] = {"balanced_calibration_matches": baseline}
            mix = learn_mix(a, c, seed)
            if mix is None:
                scores[seed]["expected"] = None
                continue
            _, net, expected, _ = mix

            def accepted(rows, net=net, expected=expected):
                return int(((identity(net, rows) > 0).sum(1) == expected[1]).sum())

            scores[seed] |= {
                "expected": expected,
                "healthy": accepted(healthy),
                "conflicts": len(changed) - accepted(changed),
            }
        result[str(pair)] = scores
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    k, *_, train, val = radial_samples(args.root)
    print(json.dumps(challenge(features(train)[:, :k], features(val)[:, :k])))
