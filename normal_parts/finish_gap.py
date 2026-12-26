"""Measure the structural Dice shortfall relative to a reference on matched images."""

import json
from pathlib import Path

from .closed_edges_results import run
from .outline_budget import bounds
from .patch_balance_results import read
from .verified_pair_results import validate


def margin(row):
    truth, hits, predicted = row
    return 40 * hits - 17 * (truth + predicted)


def deficits(reference, current):
    if reference.keys() != current.keys():
        raise ValueError("Different photographs")
    costs = {}
    total = 0
    for key, row in current.items():
        validate(row, row[0])
        validate(reference[key], row[0])
        if key.startswith("logical_anomalies/"):
            continue
        if not key.startswith(("structural_anomalies/", "good/")):
            raise ValueError("Unknown group")
        total += margin(row)
        costs[key] = margin(reference[key]) - margin(row)
    return total, costs


def evaluate(root):
    reference = run(root, return_rows=True)["screw_bag"]
    live = read(root / "normal_parts_finish_live.json.xz")
    if set(reference) != {"42", "7"} or reference.keys() != live.keys():
        raise ValueError("Expected paired inspectors")
    result = {}
    gaps = []
    for seed, record in live.items():
        rows = record["images"]
        total, losses = deficits(reference[seed], rows)
        gaps.append(losses)
        result[seed] = {
            "margin": total / 20,
            "reference_margin": (total + sum(losses.values())) / 20,
            "bounds": bounds(rows),
            "largest": {
                k: v / 20 for k, v in sorted(losses.items(), key=lambda p: -p[1])[:10]
            },
        }
    a, b = gaps
    if a.keys() != b.keys():
        raise ValueError("Different paired photos")
    common = {k: min(a[k], b[k]) / 20 for k in a if min(a[k], b[k]) > 0}
    result["shared"] = dict(sorted(common.items(), key=lambda p: -p[1])[:10])
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False, indent=2))
