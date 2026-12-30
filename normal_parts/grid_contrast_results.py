"""Recount weak material clusters and repeated shapes at unusual contrast."""

import argparse
import json
import math
from pathlib import Path

from .grid_residual_results import residual_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

# The last method supplies the mask for subsequent experiments.
METHODS = ("signal", "density", "shape", "both")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limits = record["limits"]
        if (
            not images.keys() <= base.keys()
            or len(limits) != 2
            or not all(0 <= v < math.inf for v in limits)
        ):
            raise ValueError("Invalid contrast model")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 5
        if key in images:
            kind, peak, truth, pairs = images[key]
            if (
                kind not in ("shape", "density")
                or not limits[int(kind == "density")] < peak < math.inf
                or len(pairs) != 2
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid contrast scores")
            for h, area in pairs:
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid contrast overlap")
            if kind == "shape" or prev[1] == 0:
                opts = [
                    prev,
                    pairs[0],
                    pairs[1] if kind == "density" else prev,
                    pairs[1] if kind == "shape" else prev,
                    pairs[1],
                ]
        rows[key] = (t, opts)
    return rows


def contrast_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_grid_residual_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in residual_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(contrast_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    rows = json.loads(Path("normal_parts_grid_contrast_results.json").read_text())
    for seed in ("42", "7"):
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
