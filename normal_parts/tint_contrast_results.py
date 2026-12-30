"""Recount tint predictions and compare frequency and learned color models."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_surround_results import residual_rows
from .multi_vacancy_results import annotations

METHODS = ("frequency", "neural", "grown", "guarded", "dense")


def extend(base, record):
    limits = record["limits"]
    images = record["images"]
    if (
        len(limits) != 3
        or not all(0 <= a < math.inf for a in limits)
        or limits[0] != limits[2]
        or not images.keys() <= base.keys()
    ):
        raise ValueError("Invalid normal color reference")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * (len(METHODS) + 1)
        if key in images:
            scores, truth, pairs = images[key]
            if (
                truth != t
                or len(scores) != 3
                or len(pairs) != 3
                or scores[0] != scores[2]
                or not any(a > b for a, b in zip(scores, limits, strict=True))
            ):
                raise ValueError("Invalid tint evidence")
            for j, ((h, a), score, limit) in enumerate(
                zip(pairs, scores, limits, strict=True), 1
            ):
                if (
                    type(h) != int
                    or type(a) != int
                    or not 0 <= h <= min(t, a)
                    or not 0 <= score <= a + 1e-3
                ):
                    raise ValueError("Invalid tint prediction")
                if not prev[1] and score > limit:
                    opts[j] = [h, a]
            (h, a), _, (k, b) = pairs
            if not 0 <= k - h <= b - a:
                raise ValueError("Growth removed pixels")
            if not prev[1] and scores[0] > 1.25 * limits[0] and scores[1] > limits[1]:
                opts[4] = [k, b]
            if (
                not prev[1]
                and scores[0] > limits[0]
                and (scores[0] > 0.30 * a or scores[1] > 1.1 * max(limits[1], 1.0))
            ):
                opts[5] = [k, b]
        rows[key] = (t, opts)
    return rows


def tint_rows(truth, seed, records):
    with lzma.open("normal_parts_mobile_surround_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in residual_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(tint_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_tint_contrast_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
