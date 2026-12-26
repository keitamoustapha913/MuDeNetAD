"""Measure stable brightness regions on the saved mobile inspector masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from .data import load_normals
from .patch_balance_results import read as archive
from .stable_regions import candidates, levels
from .warning_cache import score, verified_masks


def evaluate(root, folder):
    thresholds = levels(load_normals(root / "train/good"))
    base = archive(Path("normal_parts_abundance_live.json.xz"))
    out = {}
    for seed, record in base.items():
        rows = out[seed] = {}
        for key, im, mask, truth in verified_masks(root, folder, seed, record):
            rows[key] = {
                name: [
                    stability,
                    match,
                    score(part, truth),
                    score(part | mask, truth),
                    score(part & mask, truth),
                ]
                for name, (stability, match, part) in candidates(
                    im, mask, thresholds
                ).items()
            }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    report = evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(sys.argv[3], "xt") as stream:
        json.dump(report, stream, allow_nan=False)
