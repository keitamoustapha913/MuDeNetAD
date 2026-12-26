"""Audit threshold persistence and its cost on the logical task."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def replay(old, records, power, cutoff, index):
    if old.keys() != records.keys():
        raise ValueError("Unexpected photographs")
    new = old.copy()
    for k, data in records.items():
        if not data:
            continue
        stability, match, part, union, common = data[power]
        t, h, p = old[k]
        for row in (part, union, common):
            validate(row, t)
        if part[1] + h != union[1] + common[1] or part[2] + p != union[2] + common[2]:
            raise ValueError("Invalid intersection counts")
        if not 0 < stability <= 1 or match != 2 * common[2] / (part[2] + p):
            raise ValueError("Invalid region statistics")
        if stability > 0.9 and match > cutoff:
            new[k] = (part, union, common)[index]
    return new


def evaluate(root):
    base = read(root / "normal_parts_abundance_live.json.xz")
    records = read(root / "normal_parts_stable_regions.json.xz")
    if set(base) != {"42", "7"} or base.keys() != records.keys():
        raise ValueError("Unpaired fits")
    result = {}
    for s, record in base.items():
        old = record["images"]
        result[s] = {}
        for power in ("1", "2"):
            for cutoff in (0.4, 0.6, 0.8):
                for i, method in enumerate(("replace", "expand", "trim")):
                    new = replay(old, records[s], power, cutoff, i)
                    result[s][f"{power}_{cutoff}_{method}"] = {
                        "scores": summarize(new),
                        "changes": compare(old, new),
                    }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
