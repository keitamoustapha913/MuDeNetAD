"""Audit compact-part choices against earlier masks and held-out controls."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate

MODES = ("tint", "spread", "surface")


def controls(folds):
    if set(folds) != {"0", "1"} or any(len(rows) != 30 for rows in folds.values()):
        raise ValueError("Incomplete held-out checks")
    rows = folds["0"] + folds["1"]
    keys = {"intact", "light", "warm", "cool", "mild"}
    for row in rows:
        if set(row) != keys or any(m.keys() - set(MODES) for m in row.values()):
            raise ValueError("Missing or unexpected exercise")
    return {
        k: {
            mode: {
                "selected": sum(mode in r[k] for r in rows),
                "matched": sum(r[k].get(mode, False) for r in rows),
            }
            for mode in MODES
        }
        for k in sorted(keys)
    }


def replay(old, edits):
    if old.keys() != edits.keys():
        raise ValueError("Missing finish comparisons")
    outputs = {m: old.copy() for m in MODES}
    for k, maps in edits.items():
        for name, row in maps.items():
            validate(row, old[k][0])
            subset(row, old[k])
            if not row[2]:
                raise ValueError("Selected empty component")
            outputs[name][k] = row
    return outputs


def evaluate(root):
    base = read(root / "normal_parts_trim_live.json.xz")
    records = read(root / "normal_parts_compact_finish.json.xz")["runs"]
    if set(base) != {"42", "7"} or base.keys() != records.keys():
        raise ValueError("Incomplete finish fits")
    result = {"control": controls(read(root / "normal_parts_finish_control.json.xz"))}
    for s, record in base.items():
        old = record["images"]
        result[s] = {
            m: {
                "changes": compare(old, rows),
                "scores": summarize(rows),
                "effect": change(old, rows),
            }
            for m, rows in replay(old, records[s]).items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
