"""Probe the interior classifier separately and together with the rim classifier."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .open_core import OpenCore, refine
from .space_control import probes


def check(model, val, seed, *, ridges=False):
    counts = np.zeros((2, 4), int)
    rng = np.random.default_rng(seed)
    for clean, edited, prior, mask in probes(val, seed):
        if ridges:
            y, x = np.nonzero(mask)
            dy, dx = (
                np.indices(mask.shape) - np.array([y.mean(), x.mean()])[:, None, None]
            )
            angle = np.arctan2(dy, dx)
            wave = np.cos(
                angle * rng.integers(6, 56) + rng.uniform(0, 2 * np.pi)
            ) * rng.uniform(4, 32)
            wave[~prior | mask] = 0
        for j, im in enumerate([clean, edited]):
            if ridges:
                im = np.uint8((im + wave[..., None]).clip(0, 255))
            # Retain full-image area limits for openings found inside cropped probes.
            padded = cv.copyMakeBorder(im, 100, 100, 100, 100, cv.BORDER_REPLICATE)
            warning = np.pad(prior, 100)
            items = list(model.candidates(padded, warning))
            for ix, r in enumerate([model.ridge[1], -np.inf]):
                out = refine(warning, items, r, model.core[1])[100:-100, 100:-100]
                loss = (mask & ~out).sum()
                counts[j, 2 * ix : 2 * ix + 2] += [int(loss > 0), loss]
    return counts.tolist()


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    root = Path(sys.argv[1])
    train, val = [
        load_normals(root / split / "good") for split in ["train", "validation"]
    ]
    for seed in (42, 1042):
        model = OpenCore.learn(train, val, seed, wide="--wide" in sys.argv)
        for test in (42, 13, 31):
            for ridges in (True, False):
                print(
                    seed,
                    test,
                    ridges,
                    check(model, val, test, ridges=ridges),
                    flush=True,
                )
