"""Audit learned and depth-only enclosure damage masks."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .enclosure_damage import METHODS
from .enlarged_parts_results import enlarged_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limits = record["limits"]
        if (
            not images.keys() <= base.keys()
            or not 0 <= record["cut"] <= 255
            or not 0 < record["margin"] < record["high"]
            or len(limits) != len(METHODS)
            or not all(map(math.isfinite, limits))
            or limits[0] < 0
        ):
            raise ValueError("Invalid normal enclosure")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * (1 + len(METHODS))
        if key in images:
            scores, truth, pairs = images[key]
            if (
                not len(scores) == len(pairs) == len(METHODS)
                or not all(map(math.isfinite, scores))
                or scores[0] < 0
                or not any(a > b for a, b in zip(scores, limits, strict=True))
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid enclosure scores")
            for j, (value, limit, (h, area)) in enumerate(
                zip(scores, limits, pairs, strict=True), 1
            ):
                if (
                    type(h) != int
                    or type(area) != int
                    or not 0 <= h <= min(area, t)
                    or (value > limit) != (area > 0)
                ):
                    raise ValueError("Invalid enclosure mask")
                if 4 * prev[1] < area:
                    opts[j] = [h, area]
        rows[key] = (t, opts)
    return rows


def enclosure_rows(truth, seed, records):
    with lzma.open("normal_parts_enlarged_parts_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in enlarged_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(enclosure_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_enclosure_damage_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
