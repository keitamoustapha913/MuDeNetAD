"""Compare learned rim checks and wall clipping against previous masks."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .grid_contrast_results import contrast_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

# The last method supplies the mask for subsequent experiments.
METHODS = ("rim", "clipped", "both")


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        limits = record["limits"]
        if (
            not images.keys() <= base.keys()
            or len(limits) != 3
            or not all(0 <= v < math.inf for v in limits)
        ):
            raise ValueError("Invalid rim model")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * 4
        if key in images:
            side, value, truth, pairs = images[key]
            if (
                side not in (0, 1, 2)
                or not 0 <= value < math.inf
                or (value <= limits[side] if side == 2 else value >= limits[side])
                or len(pairs) != 2
                or type(truth) != int
                or truth != t
            ):
                raise ValueError("Invalid rim scores")
            for h, area in pairs:
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid rim overlap")
            old, new = pairs
            if side == 2 and (
                new[0] > old[0] or new[1] > old[1] or old[0] - new[0] > old[1] - new[1]
            ):
                raise ValueError("Clipped mask grew")
            if side != 2 and old != [0, 0]:
                raise ValueError("Unexpected prior mask")
            if prev[1] == old[1]:
                if prev[0] != old[0]:
                    raise ValueError("Prior overlap changed")
                opts = [
                    prev,
                    new if side != 2 else prev,
                    new if side == 2 else prev,
                    new,
                ]
        rows[key] = (t, opts)
    return rows


def rim_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_grid_contrast_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in contrast_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(rim_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_grid_rim_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
