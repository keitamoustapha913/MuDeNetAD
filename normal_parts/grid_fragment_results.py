"""Compare visible fragments, neural completion and missing template pixels."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .grid_material_results import material_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

# The last method supplies the mask for subsequent experiments.
METHODS = ("observed", "projected", "decoder")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limit = record["limit"]
        if (
            not images.keys() <= base.keys()
            or not 0.05 <= limit < math.inf
            or type(record["examples"]) != int
            or record["examples"] <= 0
        ):
            raise ValueError("Invalid fragment model")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 4
        if key in images:
            peak, side, cut, truth, pairs = images[key]
            if (
                not limit < peak < math.inf
                or side not in (-1, 1)
                or type(cut) != int
                or not 0 < cut < 57
                or len(pairs) != 3
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid fragment scores")
            for h, area in pairs:
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid fragment overlap")
            observed, decoded, projected = pairs
            opts = [prev, observed, projected, decoded]
        rows[key] = (t, opts)
    return rows


def fragment_rows(truth, seed, records):
    with lzma.open("normal_parts_grid_material_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in material_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(fragment_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_grid_fragment_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
