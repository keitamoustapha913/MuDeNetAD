"""Verify held-out matching scores and scales from healthy photographs."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .mobile_residue import motif_template
from .patch_search import PatchSearch
from .site_fragment import calibration
from .site_unexplained_results import mobile, read


def measure(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    template, _ = motif_template(train, PatchSearch.learn(train))
    return calibration(template, val)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    ref = read("site_fragment")
    if not {r.name for r in roots} == ref.keys() == mobile():
        raise ValueError("Supply the mobile collections")
    for root in roots:
        rows = measure(root)
        np.testing.assert_array_equal(rows, ref[root.name])
        print(root.name, len(rows), "normal validation matches reproduced")
