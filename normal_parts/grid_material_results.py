"""Recount spot and connected region masks with and without learned selection."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .grid_material import METHODS
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pair_spacing_results import spacing_rows


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limit = record["limit"]
        if (
            not images.keys() <= base.keys()
            or not 11 <= limit < math.inf
            or len(record["examples"]) != 2
            or any(type(n) != int or n <= 0 for n in record["examples"])
        ):
            raise ValueError("Invalid normal color model")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 4
        if key in images:
            peak, score, truth, pairs = images[key]
            if (
                not limit < peak < math.inf
                or not 0 <= score <= 1
                or len(pairs) != 2
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid material scores")
            for h, area in pairs:
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid material overlap")
            opts = [prev, *pairs, pairs[int(score > 0.5)]]
        rows[key] = (t, opts)
    return rows


def material_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_pair_spacing_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in spacing_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(material_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_grid_material_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
