"""Recount scene-level predictions over the complete standalone inventory."""

import argparse
import json
import math
from contextvars import ContextVar
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .region_mixture_results import mixture_rows

mixture_source = ContextVar("mixture_source", default=None)

METHODS = ("radius", "network", "empty_too", "guarded")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        low, high, empty = record["limits"]
        if not all(math.isfinite(x) and x >= 0 for x in (low, high, empty)):
            raise ValueError("Invalid healthy cutoffs")
        if not images.keys() <= base.keys():
            raise ValueError("Unexpected scene candidates")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[1]
        options = [prev] * (len(METHODS) + 1)
        if key in images:
            truth, size, (radius, score, amount) = images[key]
            if (
                truth != t
                or type(size) is not int
                or size <= 0
                or size < max(t, prev[1])
                or not all(math.isfinite(x) for x in (radius, score, amount))
                or min(radius, amount) < 0
            ):
                raise ValueError("Invalid scene measurements")
            learned = score > high
            missing = amount < empty
            decisions = (
                radius < low,
                learned,
                learned or missing,
                learned or (missing and prev[1] < size / 2),
            )
            if not any(decisions):
                raise ValueError("Inactive scene candidate")
            options = [prev] + [[t, size] if choice else prev for choice in decisions]
        rows[key] = (t, options)
    return rows


def scene_rows(truth, seed, records):
    source = mixture_source.get()
    if source is None:
        prior = json.loads(
            Path("normal_parts_region_mixture_results.json").read_text()
        )[str(seed)]
        rows = mixture_rows(truth, seed, prior)
    else:
        rows = source(truth, seed)
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in rows:
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(scene_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_scene_extent_results.json").read_text())
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
