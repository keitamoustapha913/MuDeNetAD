"""Audit material transitions against the previous occupancy experiment."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations
from .texture_occupancy_results import occupancy_rows

METHODS = ("raw_median", "raw", "neural_median", "neural")


def compare(base, record, seed):
    if record is None:
        return {k: (t, [m[-1]] * (1 + len(METHODS))) for k, (t, m) in base.items()}
    if set(record) != {"turn", "raw", "42", "7"} or record["turn"] not in range(4):
        raise ValueError("Invalid transition references")
    outputs = []
    for name in ("raw", str(seed)):
        r = record[name]
        low, high, lo, hi, center = r["range"]
        if not 0 <= low <= lo <= center <= hi <= high or r["limit"] != 2:
            raise ValueError("Invalid transition range")
        outputs.append(extend(base, r))
    rows = {}
    for key, (t, m) in base.items():
        rows[key] = (t, [m[-1], *(v[key][1][i] for v in outputs for i in (2, 1))])
    return rows


def transition_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_texture_occupancy_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in occupancy_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(transition_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(
        Path("normal_parts_material_transition_results.json").read_text()
    )
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
