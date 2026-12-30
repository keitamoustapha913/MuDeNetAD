"""Compare a fixed extension direction with an axis learned from normal components."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .grid_rim_results import rim_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

# The last method supplies the mask for subsequent experiments.
METHODS = ("fixed", "learned")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limits = record["limits"]
        if (
            not images.keys() <= base.keys()
            or len(limits) != 2
            or not all(1 <= n < math.inf for n in limits)
        ):
            raise ValueError("Invalid path calibration")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 3
        if key in images:
            offset, curve, truth, pairs = images[key]
            if (
                not 0 <= offset < math.inf
                or not 0 <= curve < math.inf
                or (offset <= limits[0] and curve <= limits[1])
                or len(pairs) != 2
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid path scores")
            for h, area in pairs:
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid path overlap")
            opts = [prev, *pairs]
        rows[key] = (t, opts)
    return rows


def path_rows(truth, seed, records):
    with lzma.open("normal_parts_grid_rim_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in rim_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(path_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    rows = json.loads(Path("normal_parts_grid_path_results.json").read_text())
    for seed in ("42", "7"):
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
