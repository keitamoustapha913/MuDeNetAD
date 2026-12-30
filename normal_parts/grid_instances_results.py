"""Recount learned grid masks alongside previous standalone predictions."""

import argparse
import itertools
import json
import lzma
from pathlib import Path

from .conserved_types_results import type_rows
from .grid_instances import METHODS
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        low, high, limit = record["limits"]
        if (
            not images.keys() <= base.keys()
            or not 0 < low < high < 320**2
            or not 0 < limit <= 255
            or record["examples"] < 1
            or len(record["axes"]) != 2
            or any(
                len(a) < 3
                or a[0] < 8
                or a[-1] >= 312
                or any(y - x < 30 for x, y in itertools.pairwise(a))
                for a in record["axes"]
            )
        ):
            raise ValueError("Invalid grid controls")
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
                raise ValueError("Invalid grid candidate")
            (a, b), (c, d) = extra[-2:]
            if a > c or b - a > d - c or not any(m[1] for m in extra):
                raise ValueError("Invalid grid boundary union")
            options = [prev] + [m if m[1] else prev for m in extra]
        rows[key] = (t, options)
    return rows


def grid_rows(truth, seed, records):
    with lzma.open("normal_parts_conserved_types_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in type_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(grid_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_grid_instances_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
