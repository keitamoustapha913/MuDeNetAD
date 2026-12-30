"""Audit position corrections on photos without an earlier prediction."""

import argparse
import json
import lzma
from math import isfinite
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .variant_extent_results import variant_rows
from .variant_positions import METHODS


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        counts = record["counts"]
        if (
            not images.keys() <= base.keys()
            or not 0.75 <= record["score"] <= 1
            or not 2 <= len(counts) <= 6
            or min(counts) <= 0
            or min(counts) < 0.1 * sum(counts)
            or record["turns"] not in range(4)
            or len(record["limits"]) != 2
            or any(not isfinite(v) or v < 0 for v in record["limits"])
            or len(record["boxes"]) != 2
            or any(not (a < 0 < b and c < 0 < d) for a, b, c, d in record["boxes"])
        ):
            raise ValueError("Invalid position controls")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * (1 + len(METHODS))
        if key in images:
            truth, extra = images[key]
            if (
                truth != t
                or len(extra) != len(METHODS)
                or any(
                    type(h) != int or type(area) != int or not 0 <= h <= min(area, t)
                    for h, area in extra
                )
            ):
                raise ValueError("Invalid position candidate")
            (h, a), (k, b), nested, final = extra
            if (
                h > k
                or a - h > b - k
                or bool(a) != bool(b)
                or not final[1]
                or final != (nested if nested[1] else extra[1])
            ):
                raise ValueError("Invalid position fusion")
            if not prev[1]:
                options = [prev] + extra
        rows[key] = (t, options)
    return rows


def position_rows(truth, seed, records):
    with lzma.open("normal_parts_variant_extent_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in variant_rows(truth, seed, prior):
        if records[p] is not None and (
            not prior[p]
            or any(records[p][k] != prior[p][k] for k in ("score", "counts", "turns"))
        ):
            raise ValueError("Changed variant discovery")
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(position_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_variant_positions_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
