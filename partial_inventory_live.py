"""Refit the combined reviewer and check every changed warning against replay."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from partial_inventory import PartialReview
from travel_audit import records
from vacant_area_live import verify


def expected(product, seed):
    out = {}
    for name, method in [
        ("role_territory", "network"),
        ("role_shortage", "observed"),
        ("travel_forecast", "reachable"),
    ]:
        data = records(name + "_results.txt")[product].get(str(seed))
        if data is None:
            continue
        for key, options in data[-1].items():
            if key in out:
                raise ValueError("Overlapping warnings")
            out[key] = options[method]
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder, seed, index, *roots = sys.argv[1:]
    result = verify(
        Path(folder),
        int(seed),
        list(map(Path, roots)),
        int(index),
        review_factory=PartialReview.fit,
    )
    if result[3] != expected(result[0], seed):
        raise ValueError("Changed warnings differ from replay")
    print(json.dumps(result, allow_nan=False))
