"""Reproduce the sample order and audit the four larger synthetic training banks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from curved_diversity import verify_draws
from normal_parts.data import load_normals
from normal_parts.site_exposure import discover, downsample, fit
from normal_parts.site_interior import crops


def compare(before, after):
    if (
        len(before) != 4
        or len(after) != 4
        or {tuple(r[1:3]) for r in after}
        != {(a, b) for a in (31, 37) for b in (31, 37)}
    ):
        raise ValueError("Missing or repeated trial")
    for previous, current in zip(before, after, strict=True):
        if (
            previous[:4] != current[:4]
            or current[-1].keys() & previous[-1].keys() != previous[-1].keys()
        ):
            raise ValueError("Trial mismatch")
        limit = max(current[4])
        alarms = []
        for k, (response, (actual, hit, area)) in current[-1].items():
            if (
                actual != previous[-1].get(k, [0, [0]])[1][0]
                or not 0 <= hit <= min(actual, area)
                or (response > limit) != (area > 0)
            ):
                raise ValueError("Invalid prediction")
            if area:
                alarms.append([k, 200 * hit / (actual + area)])
        if any(k.startswith("good/") for k, _ in alarms) != (current[5] > limit):
            raise ValueError("Inconsistent healthy maximum")
        yield [*current[1:3], limit, current[5], alarms]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    images = load_normals(Path(sys.argv[1]) / "train/good")
    support = discover(fit(downsample(images), 31), images)
    n = sum(1 for im in images for _ in crops(im, support))
    for seed in (31, 37):
        print(seed, n, verify_draws(n, 1, seed), verify_draws(n, 4, seed))

    def data(path):
        return list(map(json.loads, Path(path).read_text().splitlines()))

    for result in compare(data("curved_factor_results.txt"), data(sys.argv[2])):
        print(json.dumps(result, allow_nan=False))
