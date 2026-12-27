"""Reproduce the two starts of the neighboring spot experiment."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .companion import CompanionCheck
from .data import load_normals
from .fine_surface_check import evaluate_detector

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    records = {}
    for offset in [0, 1000]:
        check = CompanionCheck(train, val, tuple(offset + s for s in (42, 7, 13, 31)))
        record = evaluate_detector(root, check)
        print(
            offset,
            record["limits"]["controls"],
            [(k, v) for k, (t, v) in record["images"].items() if v],
            flush=True,
        )
        records[str(offset)] = record
    with lzma.open(sys.argv[2], "wt") as f:
        json.dump(records, f, allow_nan=False)
