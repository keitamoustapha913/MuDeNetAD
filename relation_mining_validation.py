"""Measure whether hard negative training preserves sensitivity to exchanges."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from relation_mining_check import fine_tune
from texture_relation_validation import compare, validation

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if len(roots) != 5 or len({r.resolve() for r in roots}) != 5:
        raise ValueError("Expected five collections")
    variants = fine_tune(roots)
    previous = {
        p: (n, results)
        for p, n, results in map(
            json.loads, Path("texture_relation_validation.txt").read_text().splitlines()
        )
    }
    for root in roots:
        good = validation(root)
        performance = {s: compare(good, model) for s, model in variants.items()}
        count, control = previous[root.name]
        if count != len(good) or any(
            row["both"] != control[str(s)]["both"] for s, row in performance.items()
        ):
            raise ValueError("Original validation ranking changed")
        print(
            json.dumps([root.name, len(good), performance], allow_nan=False), flush=True
        )
