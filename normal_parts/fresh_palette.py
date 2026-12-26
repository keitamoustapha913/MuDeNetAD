"""Pair new training starts with the same starts before validation selection."""

import json
from pathlib import Path

from .local_trace_results import compare
from .median_inspector import audit
from .patch_balance_results import read
from .repair_audit import change


def evaluate(root):
    reference = read(root / "normal_parts_local_trace.json.xz")["42"]["images"]
    before = read(root / "normal_parts_fresh_baseline.json.xz")
    after = read(root / "normal_parts_fresh_stable.json.xz")
    seeds = ("101", "202", "303")
    if set(before) != set(seeds) or before.keys() != after.keys():
        raise ValueError("Incomplete paired comparison")
    result = {}
    for mode, data in (("original", before), ("stable", after)):
        for record in data.values():
            compare(reference, record["images"])
        result[mode] = audit({s: data[s] for s in seeds})
    result["changes"] = {}
    for seed in seeds:
        old = before[seed]["images"]
        new = after[seed]["images"]
        result["changes"][seed] = {**compare(old, new), "structural": change(old, new)}
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
