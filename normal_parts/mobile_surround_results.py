"""Audit material outside a learned mobile inventory."""

import argparse
import json
import lzma
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .variant_visibility_results import visibility_rows

METHODS = ("empty", "review", "guarded")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        lengths = record["lengths"]
        limit = record["limit"]
        if (
            not images.keys() <= base.keys()
            or len(lengths) != 2
            or not 0 < lengths[0] < lengths[1]
            or type(limit) != int
            or limit < 0
            or record["examples"] < 12
        ):
            raise ValueError("Invalid normal inventory")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 4
        if key in images:
            truth, h, a = images[key]
            if (
                any(type(n) != int for n in (truth, h, a))
                or truth != t
                or not 0 <= h <= min(a, t)
                or a <= limit
            ):
                raise ValueError("Invalid residual area")
            if not prev[1]:
                opts[1] = [h, a]
            if prev[1] < a:
                opts[2] = [h, a]
            # Keep much larger warnings, including inventory shortages.
            if a > 1.05 * limit and prev[1] < 2 * a:
                opts[3] = [h, a]
        rows[key] = (t, opts)
    return rows


def residual_rows(truth, seed, records):
    with lzma.open("normal_parts_variant_visibility_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in visibility_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(residual_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_mobile_surround_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
