"""Measure the isolated regional color check across collections before using a veto."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_dense_conflict import coverage
from .shared_dense_silhouette_report import report
from .shared_dense_slots import fit, load_collections


def evaluate(roots):
    collections = load_collections(roots)
    for seed in [42, 7]:
        model = fit(collections, seed)
        for root, train in zip(roots, collections, strict=True):
            original, expanded = coverage(root, train, model, seed)
            paths = sorted(root.glob("test/*/*.png"))
            yield from report(
                root, seed, paths, {"original": original, "expanded": expanded}
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in evaluate(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
