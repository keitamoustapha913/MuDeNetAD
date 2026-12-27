"""Recount aligned material profiles under learned boundary calibration."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from .block_extent_check import measure
from .extent_mass_results import read
from .link_check import collect
from .site_gradient import proposals
from .site_hide import describe


def run(root, info):
    train, q, n, paths, shape = collect(root, describe)
    meta = info["scores"]["42"][2]
    output = proposals(train, q, n, meta)
    if output is None:
        return None
    scores, fields = output
    out = {str(j): (fields[:, j], 0.5) for j in range(fields.shape[1])}
    rows = measure(root, paths, shape, out, read("block_joint")[root.name])
    if list(rows) != info["keys"]:
        raise ValueError("Photo order changed")
    return {"scores": scores.tolist(), "rows": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    fill = read("site_fill")
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(fill):
        raise ValueError("Supply all five collections")
    data = {r.name: run(r, fill[r.name]) if fill[r.name] else None for r in roots}
    with lzma.open("normal_parts_site_gradient.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
