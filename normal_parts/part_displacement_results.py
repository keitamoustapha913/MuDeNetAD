"""Recount aligned surface changes only on previously unmarked photographs."""

import argparse
import json
from math import isfinite
from pathlib import Path

from . import pair_compatibility_results as prior
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS


def combine(items, record, seed):
    if record is not None and set(record) != set(map(str, SEEDS)):
        raise ValueError("Unexpected seeds")
    result = {}
    entry = record[str(seed)] if record is not None else None
    rows = {}
    if entry is not None:
        limits, rows = entry
        if (
            not limits
            or not all(isfinite(x) and x >= 0 for x in limits.values())
            or not rows.keys() <= items.keys()
        ):
            raise ValueError("Invalid surface calibration or unknown photograph")
    for k, (n, options) in items.items():
        old = options[-1]
        new = old
        if k in rows:
            t, h, a = rows[k]
            if not (
                all(type(v) is int for v in rows[k])
                and t == n
                and 0 <= h <= min(n, a)
                and 0 < a <= 640**2
            ):
                raise ValueError("Invalid surface counts")
            if old[1] == 0:
                new = [h, a]
        result[k] = n, [old, new]
    return result


def product_rows(truth, records, seed):
    if records.keys() != truth.keys():
        raise ValueError("Unexpected products")
    inputs = prior.product_rows(
        truth,
        json.loads(Path("normal_parts_pair_compatibility_results.json").read_text()),
        seed,
    )
    return {p: combine(items, records[p], seed) for p, items in inputs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(
        Path("normal_parts_part_displacement_results.json").read_text()
    )
    for seed in SEEDS:
        data = product_rows(truth, records, seed)
        changes = [
            (p, k, n, b)
            for p, items in data.items()
            for k, (n, (a, b)) in items.items()
            if a != b
        ]
        print(json.dumps([seed, changes, summarize_rows(data.items(), ("displaced",))]))
