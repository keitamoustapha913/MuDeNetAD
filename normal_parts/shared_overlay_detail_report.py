"""Compare the spatial grid and example count on two sets of simulated overlays."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_overlay_report as previous
from .shared_overlay_detail import Comparison


def compare_hits(seed, label, targets, rows):
    """Count gained and lost hits on matched edits, with a separate small group."""
    order = np.argsort([m.sum() for m in targets], kind="stable")
    small = np.array_split(order, 4)[0]
    before, after = [
        np.array([hit for _, hit, _ in rows[key]], bool)
        for key in ("original", "joint")
    ]
    print(
        seed,
        "paired",
        label,
        (after & ~before).sum(),
        (before & ~after).sum(),
        len(small),
        before[small].sum(),
        after[small].sum(),
        file=sys.stderr,
        flush=True,
    )


def run(roots, seed, cache=None, *, audit=None):
    previous.run(
        roots,
        seed,
        cache,
        audit=audit,
        model=Comparison,
        analyze=compare_hits,
        trials=(("overlay", 998), ("fresh", 1771)),
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
