"""Audit full retraining after validation-based component color selection."""

import json
from pathlib import Path

from .local_trace_results import compare
from .median_inspector import audit
from .patch_balance_results import read
from .repair_audit import change
from .role_palette_results import counts, evaluate


def progress(root):
    original = read(root / "normal_parts_local_trace.json.xz")
    proposed = read(root / "normal_parts_palette_live.json.xz")
    stage = read(root / "normal_parts_role_hard.json.xz")
    selection = evaluate(root, hard=True)
    order = ("42", "7", "13", "17", "23", "31")
    if set(proposed) != set(order):
        raise ValueError("Missing complete fit")
    result = audit({seed: proposed[seed] for seed in order})
    result["paired"] = {}
    for seed, record in proposed.items():
        old = original[seed]["images"]
        new = record["images"]
        if (
            selection[seed]["choice"] in ("original", "fallback")
            and original[seed] != record
        ):
            raise ValueError("Unchanged selection did not repeat")
        mismatches = compare(counts(stage[seed]), new)["changed"]
        result["paired"][seed] = {
            "counts": compare(old, new),
            "effect": change(old, new),
            "logical_overrides": [
                k for k in mismatches if k.startswith("logical_anomalies/")
            ],
        }
    result["passes"] = {
        key: sum(group[key]["passed"] for group in result["groups"].values())
        for key in ("logical_anomalies", "structural_anomalies", "combined")
    }
    return result


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
