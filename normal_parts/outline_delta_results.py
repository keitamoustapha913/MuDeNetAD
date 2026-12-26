"""Evaluate neural extensions without changing the existing opening fallback."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def replay(old, prior, fits):
    if not old.keys() == prior.keys() == fits.keys():
        raise ValueError("Unpaired photographs")
    modes = {name: old.copy() for name in ("0.9", "0.7", "0.5")}
    for k, row in old.items():
        validate(prior[k], row[0])
        if prior[k][2] and prior[k] != row:
            raise ValueError("Modified earlier warning")
        if not fits[k]:
            continue
        if not prior[k][2] or fits[k].keys() != modes.keys():
            raise ValueError("Unexpected proposals")
        previous = row
        for mode, group in modes.items():
            current = fits[k][mode]
            validate(current, row[0])
            subset(previous, current)
            group[k] = current
            previous = current
    return modes


def evaluate(root):
    data = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in ("opening_live", "spatial_tip_live", "outline_delta")
    ]
    if any(set(d) != {"42", "7"} for d in data):
        raise ValueError("Missing paired starts")
    result = {}
    for seed, record in data[0].items():
        old = record["images"]
        modes = replay(old, data[1][seed]["images"], data[2][seed])
        result[seed] = {
            m: {"scores": summarize(r), "effect": change(old, r)}
            for m, r in modes.items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
