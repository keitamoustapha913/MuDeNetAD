"""Replace the previous surface stage with its learned tracking variants."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .straight_detail_results import path_rows

METHODS = ("plain", "reflected", "sharpened", "bridged")


def compare(base, record, seed):
    # The first column holds the previous curved tracker. Every learned
    # alternative starts before that stage, even when it makes no prediction.
    rows = {k: (t, [m[-1]] + [m[0]] * len(METHODS)) for k, (t, m) in base.items()}
    if record is None:
        return rows
    run = record["runs"][str(seed)]
    limits = run["limits"]
    errors = run["errors"]
    if (
        not 0 < run["floor"] <= 1
        or len(limits) != len(METHODS)
        or limits[-1] != limits[-2]
        or errors[-1:] != errors[-2:-1]
        or any(
            len(row) != 4 or not all(1 <= x < math.inf for x in row) for row in limits
        )
        or len(errors) != len(METHODS)
        or any(
            len(row) != 2 or not all(0 <= x < math.inf for x in row) for row in errors
        )
        or not run["images"].keys() <= base.keys()
        or record["turns"] not in (0, 1)
        or not 0 < record["width"] <= 640
    ):
        raise ValueError("Invalid tracking calibration")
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


def student_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_straight_detail_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in path_rows(truth, seed, prior):
        if (records[p] is None) != (prior[p] is None):
            raise ValueError("Path eligibility changed")
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(student_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_path_student_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
