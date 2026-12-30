"""Recount learned end selection against highlighting both ends."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_pitch_results import pitch_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations

METHODS = ("both_ends", "learned_end")


def end_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_pitch_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in pitch_rows(truth, seed, prior):
        record = records[p]
        selected = None if record is None else record[str(seed)]
        # The archive stores the subset before the union for validation.
        rows = extend(base, selected)
        for _, masks in rows.values():
            masks[1], masks[2] = masks[2], masks[1]
        yield p, rows


def report(truth, seed, records):
    return summarize_rows(end_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_ends_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
