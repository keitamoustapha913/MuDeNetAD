"""Measure compact deficits with and without re-ranking the extra candidate."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from .data import load_normals
from .displaced_results import incoming
from .spare_motif import SpareMotif
from .warning_cache import score, verified_masks


def run(root, cache, *, connected=False):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    from .motif_gap import MotifGap

    model = (MotifGap if connected else SpareMotif).learn(train, val)
    print(model.limits, flush=True)
    data = {}
    for s, old in incoming(Path(".")).items():
        rows = {}
        for key, im, mask, truth in verified_masks(root, cache, s, {"images": old}):
            rows[key] = {
                n: [v, score(p, truth), score(p & mask, truth)]
                for n, (v, p) in model.responses(im).items()
            }
        data[s] = {"images": rows, "limits": model.limits}
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = run(
        Path(sys.argv[1]), Path(sys.argv[2]), connected="--connected" in sys.argv[4:]
    )
    with lzma.open(Path(sys.argv[3]), "xt") as f:
        json.dump(data, f, allow_nan=False)
