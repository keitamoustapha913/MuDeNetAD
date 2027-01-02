"""Measure the effect of learned boundaries on unusually large openings."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_rim import compare
from .shared_dense_silhouette_report import predictions, report
from .shared_palette_refine_report import load_prior


def evaluate(root, seed, archive, output=None):
    train, valid, test, fp, outputs = predictions(root, seed, archive)
    prior = outputs.pop("connected")
    del outputs
    masks, limit, changed = compare(
        train, valid, fp.depth > 0, map(read, test), prior, seed
    )
    if output is not None:
        with lzma.open(output, "xt") as stream:
            write_masks(root, seed, masks["joint"], stream)
    yield f"{root.name} {seed} radius limit {limit:.4f} replaced {changed}"
    yield from report(root, seed, test, masks)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in evaluate(
        Path(sys.argv[3]), int(sys.argv[1]), load_prior(sys.argv[2]), *sys.argv[4:]
    ):
        print(line, flush=True)
