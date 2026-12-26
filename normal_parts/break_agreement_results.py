"""Reconcile connected additions with both independently measured networks."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def replay(old, records, models, mode, policy):
    if any(old.keys() != m.keys() for m in [records, *models]):
        raise ValueError("Unpaired predictions")
    new = old.copy()
    for k, (truth, hits, area) in old.items():
        first, second = (model[k][1].get(mode) for model in models)
        if bool(first and second and area) != (mode in records[k]):
            raise ValueError("Missing or unexpected agreement check")
        if mode not in records[k]:
            continue
        row = records[k][mode][policy]
        validate(row, truth)
        if not 0 <= row[1] - hits <= row[2] - area:
            raise ValueError("Prior warning lost")
        maximum = sum if policy == "joined" else min
        if row[2] - area > maximum([first[1], second[1]]) or row[1] - hits > maximum(
            [first[0], second[0]]
        ):
            raise ValueError("Added pixels exceed available evidence")
        new[k] = row
    return new


def evaluate(root):
    base = read(root / "normal_parts_spatial_tip_live.json.xz")
    records = read(root / "normal_parts_break_agreement.json.xz")
    models = [
        read(root / f"normal_parts_local_break_{m}.json.xz") for m in ("mixed", "erase")
    ]
    if any(set(data) != {"42", "7"} for data in [base, records, *models]):
        raise ValueError("Missing inventory starts")
    result = {}
    for s, record in base.items():
        old = record["images"]
        result[s] = {}
        for mode in ("val_peak_1", "val_mass_1", "train_peak_1", "train_mass_1"):
            for policy in ("common", "joined", "pair"):
                rows = replay(
                    old,
                    records[s],
                    [model[s]["images"] for model in models],
                    mode,
                    policy,
                )
                result[s][mode + "_" + policy] = {
                    "scores": summarize(rows),
                    "changes": compare(old, rows),
                    "effect": change(old, rows),
                }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
