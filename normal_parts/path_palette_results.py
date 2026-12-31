"""Compare learned and direct palette paths without using previous predictions."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .path_student_results import compare as student_compare
from .straight_detail_results import path_rows

METHODS = ("direct", "learned")


def compare(base, previous, record, seed):
    rows = {
        k: (t, [previous[k][1][-1]] + [m[0]] * len(METHODS))
        for k, (t, m) in base.items()
    }
    if record is None:
        return rows
    run = record["runs"][str(seed)]
    limits = run["limits"]
    errors = run["errors"]
    if (
        not 0 < run["floor"] <= 1
        or not 0 < run["width"] <= 640
        or len(limits) != len(METHODS)
        or not errors
        or len(errors) != len(record["raw_errors"])
        or not all(0 <= v <= 640 for v in errors)
        or not all(v is None or 0 <= v <= 640 for v in record["raw_errors"])
        or any(
            len(row) != 4 or not all(1 <= x < math.inf for x in row) for row in limits
        )
        or not run["images"].keys() <= base.keys()
        or record["turns"] not in (0, 1)
    ):
        raise ValueError("Invalid palette calibration")
    for key, (total, options) in run["images"].items():
        t, masks = rows[key]
        if total != t or len(options) != len(METHODS) or not any(options):
            raise ValueError("Invalid path observation")
        for i, option in enumerate(options):
            if option is None:
                continue
            peaks, (hits, area) = option
            if (
                len(peaks) != 4
                or not all(v is None or math.isfinite(v) for v in peaks)
                or not any(
                    v is not None and v > limit
                    for v, limit in zip(peaks, limits[i], strict=True)
                )
            ):
                raise ValueError("Missing surface evidence")
            if (
                type(hits) is not int
                or type(area) is not int
                or not 0 <= hits <= min(t, area)
                or not 0 < area <= 640**2
            ):
                raise ValueError("Invalid surface counts")
            if not masks[i + 1][1]:
                masks[i + 1] = [hits, area]
    return rows


def palette_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_straight_detail_results.json").read_text())
    previous = json.loads(Path("normal_parts_path_student_results.json").read_text())
    if not records.keys() == previous.keys() == truth.keys():
        raise ValueError("Product set changed")
    for p, base in path_rows(truth, seed, prior):
        old = student_compare(base, previous[p], seed)
        yield p, compare(base, old, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(palette_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_path_palette_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
