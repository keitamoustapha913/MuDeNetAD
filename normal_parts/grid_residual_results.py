"""Recount masks for compact material remaining after a normal component match."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .grid_extension_results import extension_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

# The last method supplies the mask for subsequent experiments.
METHODS = ("residual", "grown")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limit = record["limit"]
        if (
            not images.keys() <= base.keys()
            or not 0 <= limit <= 1
            or sorted(record["order"]) != [0, 1, 2]
            or len(record["scale"]) != 2
            or not all(1 <= n <= 255 for n in record["scale"])
            or not 0 < record["area"] < math.inf
        ):
            raise ValueError("Invalid residual model")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 3
        if key in images:
            peak, truth, pairs = images[key]
            if (
                not limit < peak <= 1
                or len(pairs) != 2
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid residual scores")
            for h, area in pairs:
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid residual overlap")
            opts = [prev, *pairs]
        rows[key] = (t, opts)
    return rows


def residual_rows(truth, seed, records):
    with lzma.open("normal_parts_grid_extension_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in extension_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(residual_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    rows = json.loads(Path("normal_parts_grid_residual_results.json").read_text())
    for seed in ("42", "7"):
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
