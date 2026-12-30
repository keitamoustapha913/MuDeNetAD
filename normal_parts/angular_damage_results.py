"""Recount angular damage with and without revising broad inventory warnings."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .angular_damage import METHODS
from .material_regions_results import summarize_rows
from .material_residual_results import residual_rows
from .multi_vacancy_results import annotations


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        lo, hi = record["radii"]
        threshold = record["threshold"]
        if (
            not images.keys() <= base.keys()
            or not 0.6 <= record["agreement"] <= 1
            or not 0.45 < record["limit"] <= 1
            or not 0 <= lo < hi <= 14
            or not 0 <= threshold < math.inf
        ):
            raise ValueError("Invalid normal calibration")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * 4
        if key in images:
            score, size, truth, h, area = images[key]
            if (
                not threshold < score < math.inf
                or any(type(x) != int for x in (size, truth, h, area))
                or t != truth
                or not 0 <= h <= min(area, t)
                or not 0 < area <= size
                or max(t, prev[1]) > size
            ):
                raise ValueError("Invalid angular prediction")
            if prev[1] > size / 4:
                options[1] = options[3] = [h, area]
            elif not prev[1]:
                options[2] = options[3] = [h, area]
        rows[key] = (t, options)
    return rows


def angular_rows(truth, seed, records):
    with lzma.open("normal_parts_material_residual_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in residual_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(angular_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_angular_damage_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
