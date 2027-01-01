"""Estimate the value of an expansion from the distribution of network votes."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from boundary_affinity import simulate
from boundary_chain import fit_strips, votes
from boundary_negatives import intact
from boundary_utility import decide, fit
from normal_parts.data import read


def distribution(hist):
    groups = [0] * 4
    for i, count in enumerate(hist, 1):
        groups[i.bit_count() - 1] += int(count)
    return groups


def describe(area, groups, minimum):
    total = sum(groups)
    return [
        np.log1p(total / area),
        *[v / total for v in groups],
        minimum / 4,
        sum(groups[minimum - 1 :]) / total,
    ]


def split(roots, held):
    rng = np.random.default_rng(2027)
    for root in roots[:3]:
        paths = sorted((root / "validation/good").glob("*.png"))
        order = rng.permutation(len(paths))
        selected = order[32:] if held else order[:32]
        yield from (paths[i] for i in selected)


def synthetic(roots, nets, seed, held=False):
    rng = np.random.default_rng(seed + (2000 if held else 1000))
    for path in split(roots, held):
        im = read(path)
        for j in range(24):
            y, x = [rng.integers(s - 63) for s in im.shape[:2]]
            patch = im[y : y + 64, x : x + 64]
            if j % 3 == 0:
                image, m = intact(patch, rng, True)
                truth = m
            else:
                image, m, truth = simulate(patch, rng)
            v = votes(nets, image, m)
            if v.any():
                yield [
                    int(m.sum()),
                    int(truth.sum()),
                    int((truth & m).sum()),
                    *[
                        distribution(np.bincount(z, minlength=16)[1:])
                        for z in (v.ravel(), v[truth])
                    ],
                ]


def trials(rows):
    for a, n, h, groups, hits in rows:
        for i in range(4):
            extra = sum(groups[i:])
            if extra:
                gain = 2 * (h + sum(hits[i:])) / (a + n + extra) - 2 * h / (a + n)
                yield describe(a, groups, i + 1), gain


def train(rows, seed):
    return fit(list(trials(rows)), seed)


def permit(model, area, groups, minimum, limit=0.5):
    return bool(
        sum(groups[minimum - 1 :])
        and decide(model, describe(area, groups, minimum)) > limit
    )


def expand(model, nets, image, mask, minimum=4, limit=0.5):
    if not mask.any():
        return mask
    v = votes(nets, image, mask)
    groups = distribution(np.bincount(v.ravel(), minlength=16)[1:])
    if not permit(model, int(mask.sum()), groups, minimum, limit):
        return mask
    return mask | (np.array([j.bit_count() for j in range(16)])[v] >= minimum)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    print(
        json.dumps(
            list(synthetic(roots, fit_strips(roots), int(sys.argv[1]))),
            separators=(",", ":"),
        )
    )
