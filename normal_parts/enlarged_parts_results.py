"""Compare template, learned and direct contrast checks for oversized parts."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .angular_damage_results import angular_rows
from .enlarged_parts import METHODS
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        thresholds = record["thresholds"]
        if (
            not images.keys() <= base.keys()
            or not 0.6 <= record["agreement"] <= 1
            or not 1 <= record["outer"] <= 14
            or len(thresholds) != len(METHODS)
            or not all(0 <= v < math.inf for v in thresholds)
            or thresholds[0] > 1
        ):
            raise ValueError("Invalid normal references")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * (1 + len(METHODS))
        if key in images:
            scores, scale, radius, truth, h, area = images[key]
            if (
                len(scores) != len(METHODS)
                or not all(map(math.isfinite, scores))
                or not -1 <= scores[0] <= 1
                or not any(a > b for a, b in zip(scores, thresholds, strict=True))
                or scale not in (1.5, 1.8, 2.1, 2.4, 2.7)
                or not 9 < scale * radius < scale * record["outer"]
                or any(type(v) != int for v in (truth, h, area))
                or truth != t
                or not 0 <= h <= min(area, t)
                or area <= 0
            ):
                raise ValueError("Invalid oversized candidate")
            if 4 * prev[1] < area:
                for j, (value, limit) in enumerate(
                    zip(scores, thresholds, strict=True), 1
                ):
                    if value > limit:
                        opts[j] = [h, area]
        rows[key] = (t, opts)
    return rows


def enlarged_rows(truth, seed, records):
    with lzma.open("normal_parts_angular_damage_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in angular_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(enlarged_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_enlarged_parts_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
