"""Recount missing elongated material and separate the change of boundary."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .scene_extent_results import scene_rows

METHODS = ("boundary", "mass", "residual", "preserve", "both")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        lo, hi = record["lengths"]
        mass, residual = record["minimum"]
        margins = np.asarray(record["margins"])
        if (
            not 0 < lo < hi
            or not 0 <= residual <= mass
            or record["examples"] < 12
            or margins.shape != (2, 2)
            or not np.isfinite(margins).all()
            or np.any(margins < 0)
            or not images.keys() <= base.keys()
        ):
            raise ValueError("Invalid learned inventory")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * (1 + len(METHODS))
        if key in images:
            (amount, rest), (truth, h, a) = images[key]
            if (
                truth != t
                or not 0 <= h <= min(a, t)
                or not a
                or not 0 <= rest <= amount
            ):
                raise ValueError("Invalid spectrum measurements")
            region = [h, a]
            boundary = region if prev[1] > a / 2 else prev
            low = amount < mass
            single = rest < residual / 2
            options = [prev, boundary] + [
                region if alarm and not prev[1] else boundary
                for alarm in (low, single, low and single)
            ]
            options.insert(-1, region if low and single and not prev[1] else prev)
        rows[key] = (t, options)
    return rows


def spectrum_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_scene_extent_results.json").read_text())[
        str(seed)
    ]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in scene_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(spectrum_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_mobile_spectrum_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
