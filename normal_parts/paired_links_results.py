"""Recount link, support and attachment warnings alongside earlier standalone predictions."""

import argparse
import json
import lzma
from math import isfinite
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .paired_links import METHODS
from .variant_positions_results import position_rows


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        if (
            not images.keys() <= base.keys()
            or not 0.95 <= record["rate"] <= 1
            or record["turn"] not in (0, 1)
            or len(record["limits"]) != 2
            or any(not isfinite(v) or v < 1 for v in record["limits"])
            or not 0 < record["thickness"] <= 320
        ):
            raise ValueError("Invalid link controls")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * (1 + len(METHODS))
        if key in images:
            j, truth, h, area = images[key]
            if (
                any(type(x) != int for x in images[key])
                or j not in range(len(METHODS) - 1)
                or truth != t
                or not area
                or not 0 <= h <= min(area, t)
            ):
                raise ValueError("Invalid link candidate")
            if not prev[1]:
                options[j + 1] = options[-1] = [h, area]
        rows[key] = (t, options)
    return rows


def link_rows(truth, seed, records):
    with lzma.open("normal_parts_variant_positions_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in position_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(link_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_paired_links_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
