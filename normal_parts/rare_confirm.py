"""Measure fine-scale appearance novelty independently of expected position."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import read
from .five_product_audit import COUNTS
from .rare_patch import indices, tables


def response(image, table):
    ids = indices(image)
    # First two color, texture and brightness neighborhoods without position.
    local = [table[i, ids[i], 0] for i in (0, 3, 4, 7)]
    return float(cv.blur(np.mean(local, axis=0), (3, 3)).max())


def run(root):
    train = sorted(root.glob("train/good/*.png"))
    table = tables(read(p) for p in train[::3])

    def measure(paths):
        return [response(read(p), table) for p in paths]

    held = measure([p for i, p in enumerate(train) if i % 3])
    valid = measure(sorted(root.glob("validation/good/*.png")))
    test = {
        p.parent.name + "/" + p.stem: response(read(p), table)
        for p in sorted(root.glob("test/*/*.png"))
    }
    print(
        root.name,
        max(held),
        max(valid),
        sum(v > max(held + valid) for v in test.values()),
        flush=True,
    )
    return {"held": held, "validation": valid, "test": test}


if __name__ == "__main__":
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    results = {r.name: run(r) for r in roots}
    with lzma.open("normal_parts_rare_confirm.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
