"""Recount whole-row and tip predictions against the prior paired masks."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .paired_instances_results import instance_rows
from .repeated_subparts import METHODS


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        pitch, offset, lo, hi = record["layout"]
        if (
            not images.keys() <= base.keys()
            or not 0 <= record["limit"] <= 255
            or record["turn"] not in (0, 1)
            or not 0.95 <= record["rate"] <= 1
            or not 5 <= pitch <= 30
            or not math.isfinite(offset)
            or not 0 <= lo < hi <= 64
        ):
            raise ValueError("Invalid repeating pattern")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 3
        if key in images:
            score, truth, pairs = images[key]
            if (
                not 0 <= score <= 1
                or len(pairs) != 2
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid subpart scores")
            for h, area in pairs:
                if (
                    type(h) != int
                    or type(area) != int
                    or not 0 <= h <= min(area, t)
                    or area <= 0
                ):
                    raise ValueError("Invalid subpart overlap")
            if pairs[1][1] >= pairs[0][1]:
                raise ValueError("Expected smaller tip")
            opts[1] = pairs[0]
            opts[2] = pairs[int(score > 0.95)]
        rows[key] = (t, opts)
    return rows


def subpart_rows(truth, seed, records):
    with lzma.open("normal_parts_paired_instances_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in instance_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(subpart_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_repeated_subparts_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
