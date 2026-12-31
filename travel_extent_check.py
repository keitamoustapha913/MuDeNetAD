"""Measure compact support and learned occupancy from the same healthy samples."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from travel_edges import Edges
from travel_extent import Extent
from travel_planes import Hull
from travel_review import TravelReview
from travel_support import discover


def measure(root, seed, rows, planes=False, edges=False):
    extent = (Edges if edges else Hull if planes else Extent).learn(rows, seed)
    review = TravelReview.from_rows(
        rows, seed, extent, "near" if edges else "tight" if planes else "learned"
    )
    out = {}
    for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
        p, key, _, _, _, _, area = line.split()
        if p != root.name or int(area) == 0:
            continue
        path = root / "test" / (key + ".png")
        im = read(path)
        fields = review.options(im, int(area))
        if not fields:
            continue
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        out[key] = {k: count(m, truth) for k, m in fields.items()}
    return [
        review.largest_fraction,
        [
            extent.normals.tolist(),
            extent.offsets.tolist(),
            extent.gaps.tolist(),
            extent.radius,
        ]
        if planes
        else [extent.lo.tolist(), extent.hi.tolist(), extent.radius]
        if edges
        else [extent.lo.tolist(), extent.hi.tolist(), extent.radius, extent.threshold],
        out,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--planes", action="store_true")
    mode.add_argument("--edges", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for root in args.roots:
        rows = discover(load_normals(root / "train/good"))
        runs = (
            {"42": None}
            if rows is None
            else {s: measure(root, s, rows, args.planes, args.edges) for s in (42, 7)}
        )
        print(json.dumps([root.name, runs], allow_nan=False), flush=True)
