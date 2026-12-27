"""Measure whether a learned profile score depends on the surrounding rows."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .glint import encode, examples, fit, insert, patches


def variants(val, seed):
    rng = np.random.default_rng(seed)
    original = []
    for im in val:
        loc = rng.integers([11, 11], np.array(im.shape[:2]) - 11, (64, 2))
        angle = rng.uniform(-np.pi, np.pi, len(loc))
        original.append(
            patches(im, loc, np.column_stack([np.cos(angle), np.sin(angle)]))
        )
    raw = np.concatenate(original)
    extended = insert(raw, rng)
    brief = raw.copy()
    brief[:, 4] = extended[:, 4]
    shuffled = extended.copy()
    for i in range(len(shuffled)):
        shuffled[i, [0, 1, 2, 3, 5, 6, 7, 8]] = extended[
            i, rng.permutation([0, 1, 2, 3, 5, 6, 7, 8])
        ]
    return raw, brief, shuffled, extended


@torch.no_grad()
def count(net, controls):
    scores = [net(torch.from_numpy(encode(v))).flatten() for v in controls]
    return [int((z > 0).sum()) for z in scores], int((scores[-1] > scores[1]).sum())


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    controls = variants(val, 173)
    for seed in [42, 7, 13, 31]:
        net = fit(examples(train, seed), seed)
        print(seed, len(controls[0]), count(net, controls), flush=True)
