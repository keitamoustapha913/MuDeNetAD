"""Check whether unusual colors explain the mobile inspector's geometry conflicts."""

import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .data import read
from .shared_dense_mobile_report import evaluate
from .shared_dense_recount import corrections
from .shared_dense_slots import load_collections
from .shared_shade import Shade, reference, samples, train


def calibrate(images, valid, extra, area, k, seed):
    data = samples(images, seed)
    if data is None:
        return None
    shade = Shade(
        reference(images),
        distance_transform_edt(area),
        k,
        train(data, seed),
        len(data[1]),
        np.zeros(2),
    )
    for group in (images, valid, map(read, extra)):
        for im in group:
            for i, (score, _) in enumerate(shade.rank(im)):
                shade.limits[i] = max(shade.limits[i], score)
    return shade


def repair(
    images, healthy, points, nt, k, n, seed, area, raw, xy, probs, confidence, *, extra
):
    variants = {
        name: changes
        for name, _, changes in corrections(
            images, healthy, points, nt, k, n, seed, area, raw, xy, probs, confidence
        )
    }
    shade = calibrate(healthy[:nt], healthy[nt:], extra, area, k, seed)
    if shade is None:
        return
    blank = np.zeros_like(area, dtype=bool)
    options = [shade.options(im, blank) for im in images]
    for source, method in [
        ("obscured", "raw"),
        ("obscured", "neural"),
        ("obscured", "complete"),
        ("joint", "complete"),
    ]:
        local = variants[source].copy()
        for i, row in enumerate(options):
            if row[method].any():
                local[i] = row[method]
        yield f"{source}_{method}", float(shade.limits[int(method != "raw")]), local


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    cols = load_collections(roots)
    for root, train_grid in zip(roots, cols, strict=True):
        extra = sorted(root.glob("train/good/*.png"))[len(train_grid) :]
        for line in evaluate(root, cols, train_grid, partial(repair, extra=extra)):
            print(line, flush=True)
