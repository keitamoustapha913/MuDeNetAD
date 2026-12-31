"""Replace the original dent gate and compare every final photo count."""

import argparse
import json
from math import isfinite
from pathlib import Path

from . import item_indent_results as prior
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS


def checked(record):
    if record is None:
        return None
    limits, rows = record["proposals"]
    if not limits or not isfinite(record["healthy"]) or record["healthy"] < 0:
        raise ValueError("Missing or invalid calibration")
    for limit, entry in zip(limits, record["audit"], strict=True):
        high, count = entry["held"]
        values = [entry["train"], entry["validation"], high]
        if (
            type(count) is not int
            or count < 0
            or limit != max(values)
            or len(entry["sensitivity"]) != 3
            or not all(isfinite(x) and x >= 0 for x in values + entry["sensitivity"])
        ):
            raise ValueError("Inconsistent held-out limit")
    if rows.keys() != record["strengths"].keys() or any(
        not isfinite(score) or score <= min(limits)
        for score in record["strengths"].values()
    ):
        raise ValueError("Inconsistent proposal evidence")
    return record["proposals"]


def product_rows(truth, records, seed):
    if records.keys() != truth.keys():
        raise ValueError("Unexpected products")
    previous = json.loads(Path("normal_parts_item_indent_results.json").read_text())
    original = prior.prior.product_rows(
        truth,
        json.loads(Path("normal_parts_part_displacement_results.json").read_text()),
        seed,
    )
    data = {}
    for p, items in original.items():
        before = prior.combine(items, previous[p])
        after = prior.combine(items, checked(records[p]))
        data[p] = {k: (n, [before[k][1][-1], m[-1]]) for k, (n, m) in after.items()}
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_indent_context_results.json").read_text())
    for seed in SEEDS:
        data = product_rows(truth, records, seed)
        changes = [
            (p, k, n, b)
            for p, items in data.items()
            for k, (n, (a, b)) in items.items()
            if a != b
        ]
        print(json.dumps([seed, changes, summarize_rows(data.items(), ("context",))]))
