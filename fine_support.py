"""Diagnostic upper bounds for selecting whole connected regions at fixed cutoffs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import FineContext, tiles
from localization_metrics import load_mask
from normal_parts.data import read


def coverage(field, truth, cutoff):
    h, w = truth.shape
    if field.shape != ((h + 2) // 3, (w + 2) // 3) or not truth.any():
        raise ValueError("Nonempty aligned annotation required")
    n, ids = cv.connectedComponents(np.uint8(field > cutoff))
    pixels = ids.repeat(3, 0).repeat(3, 1)[:h, :w]
    area = np.bincount(pixels.ravel(), minlength=n)[1:]
    hits = np.bincount(pixels[truth], minlength=n)[1:]
    actual = int(truth.sum())
    order = np.argsort(-hits / area)
    best = (200 * hits[order].cumsum() / (actual + area[order].cumsum())).max(initial=0)
    return [actual, int(hits.sum()), int(area.sum()), len(area), float(best)]


def check(root, seed):
    def load(paths):
        return np.stack([tiles(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    model = FineContext.fit(train, seed, negatives="hard")
    paths = sorted((root / "test/structural_anomalies").glob("*.png"))
    shape = read(paths[0]).shape[:2]
    output = {}
    for path, field in zip(paths, model.fields(load(paths)), strict=True):
        truth = load_mask(root, path.parent.name, path, shape)
        output[path.stem] = [coverage(field, truth, t) for t in (0, -2, -4)]
    return output


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        print(
            json.dumps([root.name, check(root, int(sys.argv[1]))], allow_nan=False),
            flush=True,
        )
