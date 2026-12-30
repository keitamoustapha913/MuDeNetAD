"""Compare the learned material envelope with and without observed obstructions."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .variant_detail_results import detail_rows

# The last method supplies the mask for subsequent experiments.
METHODS = ("solid", "visible")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limits = record["limits"]
        if (
            not images.keys() <= base.keys()
            or len(limits) != 3
            or not 0 <= record["chroma"] <= 255
            or not all(0 <= n < math.inf for n in limits)
        ):
            raise ValueError("Invalid visibility calibration")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 3
        if key in images:
            dist, contrast, truth, pairs = images[key]
            if (
                len(dist) != 3
                or not all(a < b < math.inf for a, b in zip(limits, dist, strict=True))
                or not record["chroma"] < contrast <= 255
                or len(pairs) != 2
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid visibility scores")
            for h, area in pairs:
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid visibility overlap")
            (h, a), (k, b) = pairs
            if not 0 <= h - k <= a - b:
                raise ValueError("Obstruction enlarged mask")
            opts = [prev, *pairs]
        rows[key] = (t, opts)
    return rows


def visibility_rows(truth, seed, records):
    with lzma.open("normal_parts_variant_detail_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in detail_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(visibility_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_variant_visibility_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
