"""Measure end selection on pairs from normal photos and replay only matched alarms."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def replay(old, proposals, mode):
    result = old.copy()
    for key, (t, masks) in proposals.items():
        validate(old[key], t)
        if old[key][1:] == masks["both"]:
            row = [t, *masks[mode]]
            validate(row, t)
            result[key] = row
    return result


def evaluate(root):
    prior = read(root / "normal_parts_fragment_search_live.json.xz")
    proposals = read(root / "normal_parts_free_end.json.xz")
    if prior.keys() != proposals.keys():
        raise ValueError("Unpaired fits")
    reports = {}
    for seed, record in proposals.items():
        old = prior[seed]["images"]
        val = record["validation"]
        accuracy = {k: sum(v[k] for v in val) / len(val) for k in val[0]}
        results = {}
        best = max(accuracy, key=accuracy.get)
        for name in accuracy:
            for offset in (0.5, 0.75, 1.0):
                mode = f"{name}_{offset}"
                new = replay(old, record["images"], mode)
                results[mode] = {
                    "metrics": summarize(new),
                    "changes": {k: [old[k], new[k]] for k in new if old[k] != new[k]},
                }
                if offset == 1 and name == best:
                    results[mode]["effect"] = change(old, new)
        reports[seed] = {
            "validation": accuracy,
            "count": len(val),
            "choice": best,
            "results": results,
        }
    return reports


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
