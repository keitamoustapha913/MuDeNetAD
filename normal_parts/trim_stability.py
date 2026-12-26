"""Refit the neural trimming stage and verify each cached baseline."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .edge_quality import learn, proposals
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def run(root, cache, starts):
    train = load_normals(root / "train/good")
    models = {s: learn(train, int(s), trim=True) for s in starts}
    base = read(Path("normal_parts_spatial_tip_live.json.xz"))
    reference = read(Path("normal_parts_edge_trim.json.xz"))
    result = {}
    for seed, record in base.items():
        rows = result[seed] = {s: {} for s in starts}
        for key, image, mask, truth in verified_masks(root, cache, seed, record):
            for s, model in models.items():
                target = (
                    proposals(model, image, mask, 3, trim=True)[0.75]
                    if mask.any()
                    else mask
                )
                row = score(target, truth)
                if seed == s and row != reference[s]["images"][key].get(
                    "3_0.75", record["images"][key]
                ):
                    raise ValueError(f"Different trimming fit at {seed}/{key}")
                rows[s][key] = row
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[4:])
    with lzma.open(sys.argv[3], "xt") as stream:
        json.dump(result, stream, allow_nan=False)
