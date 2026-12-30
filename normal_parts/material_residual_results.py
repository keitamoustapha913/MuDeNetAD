"""Audit conditional appearance changes and the learned level-shift rejection."""

import argparse
import json
import lzma
from pathlib import Path

from .material_regions_results import summarize_rows
from .material_residual import METHODS
from .multi_vacancy_results import annotations
from .texture_spread_results import spread_rows


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        counts = record["counts"]
        if (
            not images.keys() <= base.keys()
            or not 0.75 <= record["score"] <= 1
            or not 2 <= len(counts) <= 6
            or min(counts) <= 0
            or min(counts) < 0.1 * sum(counts)
            or record["turns"] not in range(4)
            or not 0 < record["threshold"] < float("inf")
        ):
            raise ValueError("Invalid material controls")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * (1 + len(METHODS))
        if key in images:
            local, confidence, bound, truth, h, area = images[key]
            if (
                type(local) != bool
                or not 0 <= confidence <= 1
                or (not local and confidence != 0)
                or any(type(x) != int for x in (bound, truth, h, area))
                or truth != t
                or min(bound, area) <= 0
                or not 0 <= h <= min(area, t)
            ):
                raise ValueError("Invalid material candidate")
            if local and prev[1] < bound:
                options[-1] = [h, area]
                if confidence > 0.5:
                    options[1] = options[3] = [h, area]
            elif not local and not prev[1]:
                options[2] = options[3] = options[-1] = [h, area]
        rows[key] = (t, options)
    return rows


def residual_rows(truth, seed, records):
    with lzma.open("normal_parts_texture_spread_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in spread_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(residual_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_material_residual_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
