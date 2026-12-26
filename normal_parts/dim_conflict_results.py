"""Audit conflicts by replaying each dim network against both full inspectors."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .verified_pair_results import validate


def policies(old, changes):
    if changes.keys() - old.keys():
        raise ValueError("Unrecognized photographs")
    options = {
        mode: old.copy() for mode in ("silent", "disjoint", "replace", "compact")
    }
    for k, data in changes.items():
        candidate, shared, new = (
            data[name] for name in ("candidate", "shared", "resolved")
        )
        for row in (candidate, shared, new):
            validate(row, old[k][0])
        subset(shared, candidate)
        subset(shared, old[k])
        if not candidate[2] or new != (old[k] if shared[2] else candidate):
            raise ValueError("Wrong conflict resolution")
        options["replace"][k] = candidate
        options["disjoint"][k] = new
        if not old[k][2]:
            options["silent"][k] = new
        if not old[k][2] or 2 * candidate[2] < old[k][2]:
            options["compact"][k] = new
    return options


def evaluate(root):
    base = read(root / "normal_parts_trim_live.json.xz")
    fits = read(root / "normal_parts_dim_conflict.json.xz")
    if set(base) != {"42", "7"} or set(fits) != {"42", "7", "13", "31"}:
        raise ValueError("Missing complete fits")
    result = {}
    for s, record in base.items():
        old = record["images"]
        result[s] = {}
        for seed, stage in fits.items():
            runs = stage["runs"]
            if runs.keys() != base.keys() or {
                k: v["candidate"] for k, v in runs["42"].items()
            } != {k: v["candidate"] for k, v in runs["7"].items()}:
                raise ValueError("Changed source predictions")
            result[s][seed] = {
                mode: {"scores": summarize(rows), "changes": compare(old, rows)}
                for mode, rows in policies(old, runs[s]).items()
            }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
