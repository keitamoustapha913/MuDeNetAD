"""Diagnostic only: maximum Dice if prediction must include entire grid cells."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS, SPLITS


def best(truth, side):
    h, w = truth.shape
    if not 1 <= side <= min(h, w) or not truth.any():
        raise ValueError("Need a nonempty mask and nonempty cells")
    y, x = (np.arange(side + 1) * n // side for n in (h, w))
    areas = np.outer(np.diff(y), np.diff(x)).ravel()
    hits = np.add.reduceat(
        np.add.reduceat(truth, y[:-1], axis=0), x[:-1], axis=1
    ).ravel()
    # At an optimum D, including any cell with density > D/2 improves Dice.
    ids = np.argsort(-hits / areas)
    return (200 * hits[ids].cumsum() / (hits.sum() + areas[ids].cumsum())).max()


def run(roots):
    if len(roots) != 5 or {r.name for r in roots} != COUNTS.keys():
        raise ValueError("Supply the five collections")
    sizes = (8, 16, 32, 64)
    for i, group in enumerate(SPLITS[1:], 1):
        all_rows = []
        for root in roots:
            rows = []
            for path in sorted((root / "test" / group).glob("*.png")):
                truth = load_mask(root, group, path, read(path).shape[:2])
                rows.append([best(truth, s) for s in sizes])
            if len(rows) != COUNTS[root.name][i]:
                raise ValueError("Incomplete test split")
            print(group, root.name, len(rows), np.mean(rows, 0), flush=True)
            all_rows.extend(rows)
        print(group, "overall", len(all_rows), np.mean(all_rows, 0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    run(list(map(Path, sys.argv[1:])))
