"""Recompute the divider experiment in a full scene with cross-product landmarks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from divider_presence import install
from normal_parts.data import load_normals
from normal_parts.live_evaluate import TARGETS, score
from normal_parts.live_resume import fit_one, live_layout, measure


def compare(path):
    before, after = {}, {}
    for line in path.read_text().splitlines():
        key, *data = line.split()
        n, h, p, h2, p2 = map(int, data)
        if key in before:
            raise ValueError(f"Duplicate photo {key}")
        before[key] = [n, h, p]
        after[key] = [n, h2, p2]
    return before, after


def verify(roots, index, seed):
    prepared = [live_layout.prepare(root, seed) for root in roots]
    root = roots[index]
    scene = fit_one(roots, prepared, seed, index)
    updated = install(
        scene,
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
    )
    if updated is scene:
        raise ValueError("No qualifying divider model")
    return measure(root, updated)


def report(before, after):
    delta = {}
    for key, (n, h, p) in after.items():
        total, baseline, area = before[key]
        if n != total:
            raise ValueError(f"Changed annotation for {key}")
        if (h, p) != (baseline, area):
            delta[key] = 200 * h / max(n + p, 1) - 200 * baseline / max(n + area, 1)
    return {
        "photos": len(before),
        "delta": delta,
        "scores": {k: [score(v, k) for v in [before, after]] for k in TARGETS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("--verify", type=Path, nargs="+")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    saved = Path(__file__).with_name(f"divider_live_{args.seed}.txt")
    old, new = compare(saved)
    if args.verify:
        if args.index is None or not 0 <= args.index < len(args.verify):
            parser.error("Provide the zero-based target index")
        actual = verify([p.resolve() for p in args.verify], args.index, args.seed)
        if actual != new:
            raise ValueError("Fresh per-image counts differ")
    print(json.dumps(report(old, new), allow_nan=False))
