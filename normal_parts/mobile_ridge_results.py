"""Measure the effect of following the ends of smooth elongated items."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .tint_contrast_results import tint_rows

METHODS = ("line", "extended")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        if not images.keys() <= base.keys() or not 0 <= record["limit"] < math.inf:
            raise ValueError("Invalid normal ridge reference")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 3
        if key in images:
            score, truth, pairs = images[key]
            if truth != t or not record["limit"] < score < math.inf or len(pairs) != 2:
                raise ValueError("Invalid ridge evidence")
            for h, a in pairs:
                if type(h) != int or type(a) != int or not 0 <= h <= min(t, a):
                    raise ValueError("Invalid ridge overlap")
            (h, a), (k, b) = pairs
            if not 0 <= k - h <= b - a:
                raise ValueError("Extension removed pixels")
            if not prev[1]:
                opts = [prev, *pairs]
        rows[key] = (t, opts)
    return rows


def ridge_rows(truth, seed, records):
    with lzma.open("normal_parts_tint_contrast_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in tint_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(ridge_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_ridge_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
