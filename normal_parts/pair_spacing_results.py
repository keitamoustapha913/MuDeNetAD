"""Recount spacing and detached material separately on both preceding runs."""

import argparse
import json
import lzma
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pair_spacing import METHODS
from .repeated_subparts_results import subpart_rows


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        gap, area = record["limits"]
        pitch, _, lo, hi = record["layout"]
        if (
            not images.keys() <= base.keys()
            or not 0 <= record["limit"] <= 255
            or not 5 <= pitch <= 30
            or not 0 <= lo < hi <= 64
            or not 0 <= gap < 100
            or not 20 <= area <= 51200
        ):
            raise ValueError("Invalid normal spacing")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 4
        if key in images:
            (g, a), truth, h, n = images[key]
            if (
                any(type(x) != int for x in (g, a, truth, h, n))
                or not 0 <= g < 100
                or not 0 <= a <= 51200
                or truth != t
                or not 0 <= h <= min(n, t)
                or n <= 0
                or (g <= gap and a <= area)
            ):
                raise ValueError("Invalid pair geometry")
            opts[1 if g > gap else 2] = opts[-1] = [h, n]
        rows[key] = (t, opts)
    return rows


def spacing_rows(truth, seed, records):
    with lzma.open("normal_parts_repeated_subparts_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in subpart_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(spacing_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_pair_spacing_results.json").read_text())
    for seed in ("42", "7"):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
