"""Fit the same two independent material reviews on each product."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_weave_live import SEEDS, check


def run(root):
    results = []
    for name in ("live", "alternate"):
        total, rows = check(root, SEEDS[name])
        results.append([total, {k: v["full"] for k, v in rows.items()}])
    return root.name, results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))
