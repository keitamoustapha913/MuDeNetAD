"""Recount variable material predictions over all prior inventory decisions."""

import argparse
import json
import lzma
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_recheck_results import recheck_rows
from .multi_vacancy_results import annotations
from .variant_extent import METHODS


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        lo, normal, hi = record["limits"]
        a, b, c, d, center, half, end = record["layout"]
        counts = record["counts"]
        if (
            not images.keys() <= base.keys()
            or not 0.75 <= record["score"] <= 1
            or not 2 <= len(counts) <= 6
            or min(counts) < 0.1 * sum(counts)
            or record["turns"] not in range(4)
            or not 0 <= lo <= normal <= hi <= 96
            or not 0 < a < b < c < d < end <= 96
            or not 0 < half < center
        ):
            raise ValueError("Invalid variant controls")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * (len(METHODS) + 1)
        if key in images:
            truth, level, conflict, extra = images[key]
            if (
                truth != t
                or not 0 <= level <= end
                or type(conflict) is not bool
                or (lo <= level <= hi and not conflict)
                or len(extra) != len(METHODS)
                or any(not 0 <= h <= min(area, t) for h, area in extra)
            ):
                raise ValueError("Invalid variant candidate")
            _, _, (h, area), (u, v) = extra
            if (
                extra[int(conflict)] != extra[-1]
                or extra[int(not conflict)] != [0, 0]
                or u > h
                or v - u > area - h
            ):
                raise ValueError("Invalid visible region")
            options = [prev] + [opt if opt[1] else prev for opt in extra]
        rows[key] = (t, options)
    return rows


def variant_rows(truth, seed, records):
    with lzma.open("normal_parts_mobile_recheck_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in recheck_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(variant_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_variant_extent_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
