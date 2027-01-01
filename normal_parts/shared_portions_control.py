"""Break the grouping of healthy items while preserving their appearances."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_blends as blends
from . import shared_portions as parts
from . import shared_roles as roles
from .data import read


def compare(images, valid, seed):
    model = blends.select(images, blends.Blends.learn(images, valid, seed))
    for part in parts.Portions.learn(model, images, valid, seed):
        x = np.stack(
            [
                parts.descriptors(im, parts.peaks(parts.field(im), part.region))
                for bank in (images, valid)
                for im in bank
            ]
        )
        n = len(images)
        train = x[:n]
        shuffled = (
            np.random.default_rng(seed)
            .permutation(train.reshape(-1, x.shape[-1]))
            .reshape(train.shape)
        )
        for key, data in [("intact", train), ("shuffled", shuffled)]:
            net = roles.partition(data, 2, seed)
            counts = roles.probs(net, x).argmax(-1).sum(1)
            yield (
                seed,
                key,
                *np.bincount(counts[:n], minlength=part.count + 1),
                *np.bincount(counts[n:], minlength=part.count + 1),
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    images = np.stack(
        [read(p) for p in sorted((root / "train/good").glob("*.png"))[:96]]
    )
    valid = np.stack(
        [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
    )
    for seed in [42, 7]:
        for row in compare(images, valid, seed):
            print(*row, flush=True)
