"""Recount periodic regions with and without their expected ends."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_ridge_results import extend, ridge_rows
from .multi_vacancy_results import annotations

METHODS = ("periodic", "with_end")


def pitch_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_ridge_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in ridge_rows(truth, seed, prior):
        record = records[p]
        if record is not None and (
            type(record["examples"]) != int
            or record["examples"] < 4
            or len(record["ratios"]) != 3
            or not all(0 < a < math.inf for a in record["ratios"])
        ):
            raise ValueError("Invalid normal texture references")
        yield p, extend(base, record)


def report(truth, seed, records):
    return summarize_rows(pitch_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_pitch_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
