"""Simulate fine boundary errors with intact controls on the same painted marks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from boundary_chain import fit_strips, votes
from boundary_negatives import intact
from boundary_support_vote import distribution, split
from normal_parts.data import read


def paired(patch, rng):
    image, truth = intact(patch, rng, bool(rng.integers(2)))
    # Alternate reference errors without changing the image or annotation.
    inner = (
        cv.erode(truth.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
        > 0
    )
    if not inner.any():
        return
    for m in (inner, truth):
        yield image, m, truth


def simulate(roots, nets, seed):
    rng = np.random.default_rng(seed + 3000)
    rows = [[], []]
    for path in split(roots, False):
        im = read(path)
        for _ in range(12):
            y, x = [rng.integers(s - 63) for s in im.shape[:2]]
            for i, (image, m, t) in enumerate(paired(im[y : y + 64, x : x + 64], rng)):
                v = votes(nets, image, m)
                if v.any():
                    rows[i].append(
                        [
                            int(m.sum()),
                            int(t.sum()),
                            int((m & t).sum()),
                            *[
                                distribution(np.bincount(z, minlength=16)[1:])
                                for z in (v.ravel(), v[t])
                            ],
                        ]
                    )
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    nets = fit_strips(roots)
    for seed in (42, 7):
        print(
            json.dumps([seed, simulate(roots, nets, seed)], separators=(",", ":")),
            flush=True,
        )


def fitted(seed):
    from boundary_support_vote import train

    data = dict(
        json.loads(line)
        for line in Path("boundary_support_shift.txt").read_text().splitlines()
    )
    inner, intact_rows = data[seed]
    return train(inner + intact_rows, seed)
