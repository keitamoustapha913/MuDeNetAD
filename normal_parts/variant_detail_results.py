"""Recount aligned print differences and independent orientation decisions."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .grid_path_results import path_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

# The last method supplies the mask for subsequent experiments.
METHODS = ("coarse", "detail", "rotation", "both")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        if (
            not images.keys() <= base.keys()
            or not 0 < record["limit"] < math.inf
            or not 0 < record["strength"] <= 1
            or len(record["spread"]) != 2
            or not all(0 <= n < math.inf for n in record["spread"])
        ):
            raise ValueError("Invalid print calibration")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 5
        if key in images:
            kind, truth, pairs = images[key]
            if (
                kind not in ("symbol", "frame", "detail")
                or len(pairs) != 2
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid print scores")
            for h, area in pairs:
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid print overlap")
            opts = [
                prev,
                pairs[0],
                pairs[1] if kind == "detail" else prev,
                prev if kind == "detail" else pairs[1],
                pairs[1],
            ]
        rows[key] = (t, opts)
    return rows


def detail_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_grid_path_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in path_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(detail_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_variant_detail_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
