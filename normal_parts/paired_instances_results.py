"""Compare rectangular proposals with grayscale segmentation and count review."""

import argparse
import json
import lzma
from pathlib import Path

from .enclosure_damage_results import enclosure_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .paired_instances import METHODS


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        refs = record["references"]
        if (
            not images.keys() <= base.keys()
            or not 0 <= record["cut"] <= 255
            or record["turn"] not in (0, 1)
            or not 0.95 <= record["rate"] <= 1
            or len(refs) != 2
            or not all(0 <= a < b < 320 and 0 <= c <= 255 for a, b, c in refs)
        ):
            raise ValueError("Invalid pair calibration")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * (1 + len(METHODS))
        if key in images:
            truth, pairs = images[key]
            if (
                len(pairs) != 3
                or type(truth) != int
                or truth != t
                or not any(a for h, a in pairs)
                or (pairs[1][1] and pairs[1] != pairs[2])
            ):
                raise ValueError("Inconsistent component prediction")
            for j, (h, area) in enumerate(pairs, 1):
                if type(h) != int or type(area) != int or not 0 <= h <= min(area, t):
                    raise ValueError("Invalid component overlap")
                if area:
                    opts[j] = [h, area]
            if pairs[0][1] and pairs[2][1]:
                opts[4] = pairs[2]
        rows[key] = (t, opts)
    return rows


def instance_rows(truth, seed, records):
    with lzma.open("normal_parts_enclosure_damage_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in enclosure_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(instance_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_paired_instances_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
