"""Measure whether independently trained groups agree about each cell's peers."""

import sys
from pathlib import Path

import cv2 as cv
import torch
from torch.nn.functional import cosine_similarity

from .data import read
from .shared_predictive_groups import Normal, describe, fit, links


def stability(train, seed):
    halves = []
    for group in (train[::2], train[1::2]):
        x = Normal.learn(group).apply(group)
        halves.append(links(fit(x, seed + len(halves))))
    a, b = halves
    perm = torch.randperm(len(a), generator=torch.Generator().manual_seed(seed))
    control = b[perm][:, perm]
    return [float(cosine_similarity(a, peer).mean()) for peer in (b, control)]


def report(train, name):
    for seed in [42, 7]:
        actual, control = stability(train, seed)
        yield f"{seed} {name} {actual:.4f} {control:.4f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        train = torch.stack(
            [describe(read(p)) for p in sorted(root.glob("train/good/*.png"))[:96]]
        )
        for line in report(train, root.name):
            print(line, flush=True)
