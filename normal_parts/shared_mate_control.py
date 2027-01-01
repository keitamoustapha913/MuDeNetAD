"""Hold detection fixed and compare inferred missing lengths with modal counts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import extent_sets as ext
from . import length_completion as lc
from . import length_recovery as lr
from .data import load_normals, read
from .shared_mate import midvals


def modal(sets, n, classes):
    inventories = [np.bincount(a, minlength=classes) for a in sets if len(a) == n]
    values, counts = np.unique(inventories, axis=0, return_counts=True)
    return values[counts.argmax()], int(counts.max()), len(inventories)


def compare(fit, rows, floor, images, seed):
    models, rec, sizes, span, reference = fit
    model, detector = models[seed]
    limit = rec[seed]["limit"]
    n = model[1]
    sets = [[k for k, _ in lc.groups(r, sizes)] for r in rows]
    counts, freq, total = modal(sets, n, len(sizes))
    eligible = matched = 0
    for im in images:
        view = lr.short.observe(im, min(sizes))
        s, z = lr.measure(view, detector, span)
        if s <= limit:
            continue
        result = lr.masks(
            im, ext.proposals(im), view, z, model, sizes, span, limit, reference
        )
        if result is None:
            continue
        seen, pred, masks = result
        m = masks[-1]
        if (
            not m.any()
            or (max(pred) < 0.5 and sum(seen) >= n)
            or np.median(cv.cvtColor(im, cv.COLOR_BGR2GRAY)[m]) >= floor
        ):
            continue
        eligible += 1
        absent = sizes[counts > seen]
        if len(absent) == 0:
            continue
        ids = lr.fragments(view, z, span, n, limit)[: max(1, n - sum(seen))]
        refine = lr.align(im)
        other = np.logical_or.reduce(
            [lr.projection(view, ii, absent.max(), span, m.shape, refine) for ii in ids]
        )
        matched += int(np.array_equal(other, m))
    return counts.tolist(), freq, total, eligible, matched


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    fitted = lr.fit_normal(list(train[::3]), list(valid))
    rows = [ext.proposals(im) for im in train[::3]]
    floor = np.percentile(midvals(train, rows, fitted[2]), 5)
    for seed in (42, 7):
        print(
            seed,
            compare(
                fitted,
                rows,
                floor,
                (read(p) for p in sorted((root / "test").glob("*/*.png"))),
                seed,
            ),
        )
