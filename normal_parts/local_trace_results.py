"""Pair all six retrained inspectors and audit the effect on each defect group."""

import json
from pathlib import Path

from .median_inspector import audit
from .patch_balance_results import read
from .verified_pair_results import validate


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError("Mismatched photographs")
    changed = []
    for key, prior in before.items():
        current = after[key]
        for row in (prior, current):
            validate(row, prior[0])
        if prior != current:
            changed.append(key)
    return {
        "changed": changed,
        "recovered": [k for k in changed if before[k][1] == 0 < after[k][1]],
        "lost": [k for k in changed if after[k][1] == 0 < before[k][1]],
    }


def evaluate(root):
    old = read(root / "normal_parts_supported_live.json.xz") | read(
        root / "normal_parts_supported_extra.json.xz"
    )
    new = read(root / "normal_parts_local_trace.json.xz")
    order = ("42", "7", "13", "17", "23", "31")
    if set(new) != set(order) or new.keys() != old.keys():
        raise ValueError("Expected six paired starts")
    report = audit({s: new[s] for s in order})
    report["changes"] = {s: compare(old[s]["images"], new[s]["images"]) for s in order}
    report["passes"] = {
        group: sum(v[group]["passed"] for v in report["groups"].values())
        for group in ("logical_anomalies", "combined", "structural_anomalies")
    }
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
