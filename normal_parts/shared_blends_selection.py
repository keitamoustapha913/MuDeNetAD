"""Refit normal-only eligibility for interior material regions."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_blends import Blends, exchangeable, variability


def run(roots, seed, interior=True):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    for root in roots:
        images = np.stack(
            [read(p) for p in sorted((root / "train/good").glob("*.png"))[:96]]
        )
        valid = np.stack(
            [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
        )
        model = Blends.learn(images, valid, seed)
        values = [] if model is None else variability(images, model.masks, interior)
        key = (
            "unchanged"
            if model is None
            else "prefer"
            if exchangeable(values)
            else "prior"
        )
        stats = " ".join(f"{a:.3f}/{b:.3f}/{c:.3f}" for a, b, c in values)
        yield f"{seed} {root.name} {key} {len(values)} {stats}".strip()


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    interior = not mode.endswith("-edges")
    mode = mode.removesuffix("-edges")
    result = []
    for row in run(list(map(Path, paths)), int(seed), interior):
        print(row, flush=True)
        result.append(row)
    variant = "interior" if interior else "selection"
    path = Path(f"shared_blends_{variant}_{int(seed)}.txt")
    data = "\n".join(result) + "\n"
    if mode == "write":
        path.write_text(data)
    elif mode != "verify" or path.read_text() != data:
        raise ValueError("Expected verify with matching results or write")
