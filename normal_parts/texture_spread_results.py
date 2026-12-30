"""Audit predicted material extent and compare against previous standalone masks."""

import argparse
import json
import lzma
from pathlib import Path

from .grid_instances_results import grid_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .texture_spread import METHODS


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limits = record["limits"]
        roles = record["roles"]
        a, b = record["areas"]
        if (
            not images.keys() <= base.keys()
            or not 0 < a < b
            or len(roles) != 2
            or min(roles) < 1
            or len(set(roles)) != 2
            or len(limits) != 2
            or any(not 0.2 <= v < 1 for v in limits)
        ):
            raise ValueError("Invalid spread controls")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * (1 + len(METHODS))
        if key in images:
            truth, p, extra = images[key]
            if (
                truth != t
                or len(p) != 3
                or any(not 0 <= v <= 1 for v in p)
                or abs(sum(p) - 1) > 1e-5
                or len(extra) != 2
                or any(
                    type(h) != int
                    or type(area) != int
                    or not area
                    or not 0 <= h <= min(area, t)
                    for h, area in extra
                )
            ):
                raise ValueError("Invalid spread candidate")
            j = int(p[2] > p[1])
            (a, b), (c, d) = extra
            if (
                p[j + 1] <= limits[j]
                or c > a
                or d - c > b - a
                or (not j and extra[0] != extra[1])
            ):
                raise ValueError("Invalid spread decision")
            # Keep broad earlier masks, including full exchanges between compartments.
            if not prev[1] or (j and prev[1] < d):
                options[j + 1] = options[-2] = extra[0]
                options[-1] = extra[1]
        rows[key] = (t, options)
    return rows


def spread_rows(truth, seed, records):
    with lzma.open("normal_parts_grid_instances_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in grid_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(spread_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_texture_spread_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
