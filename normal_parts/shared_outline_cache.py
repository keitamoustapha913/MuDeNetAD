"""Reproduce the material report before caching its expanded union masks."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_residual_material_report import report


def key(prefix, path):
    return "/".join([*prefix.split()[:2], path.parent.name, path.name])


def write(roots, dest):
    masks = {}

    def capture(prefix, path, rows):
        masks[key(prefix, path)] = np.packbits(rows["both_grown"])

    if (
        report(roots, capture)
        != Path("shared_residual_material_results.txt").read_text()
    ):
        raise ValueError("Material report changed")
    np.savez_compressed(dest, **masks)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    dest, *roots = map(Path, sys.argv[1:])
    write(roots, dest)
