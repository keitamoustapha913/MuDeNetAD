"""Audit how well the hidden-object exercise transfers to real products."""

import json
from math import isfinite
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .verified_pair_results import validate


def replay(old, record):
    held = record["held"]
    if len(held) != 60:
        raise ValueError("Incomplete controls")
    for clean, hidden, row in held:
        validate(row, row[0])
        if not row[0] or not all(isfinite(x) and x >= 0 for x in (clean, hidden)):
            raise ValueError("Invalid held-out control")
    limit = max(r[0] for r in held)
    detected = sum(z > limit for _, z, _ in held)
    mean = float(np.mean([200 * h / (t + p) for _, _, (t, h, p) in held]))
    variants = {m: old.copy() for m in ("silent", "touch", "half", "replace", "larger")}
    for k, (mass, proposal, shared) in record["changes"].items():
        t, h, p = old[k]
        validate(proposal, t)
        validate(shared, t)
        subset(shared, proposal)
        subset(shared, old[k])
        if not isfinite(mass) or mass <= limit or not proposal[2]:
            raise ValueError("Unsupported proposal")
        _, a, b = proposal
        _, c, d = shared
        union = [t, h + a - c, p + b - d]
        validate(union, t)
        variants["replace"][k] = proposal
        if not p:
            variants["silent"][k] = proposal
        if b > p:
            variants["larger"][k] = proposal
        if d:
            variants["touch"][k] = union
            if 2 * d >= min(p, b):
                variants["half"][k] = union
    return {"limit": limit, "detected": detected, "mean": mean}, variants


def evaluate(root):
    data = read(root / "normal_parts_withheld_object.json.xz")
    base = read(root / "normal_parts_trim_live.json.xz")
    if set(base) != {"42", "7"} or data.keys() != base.keys():
        raise ValueError("Unpaired fits")
    result = {}
    for seed, record in data.items():
        old = base[seed]["images"]
        control, variants = replay(old, record)
        result[seed] = {
            "control": control,
            "methods": {
                m: {
                    "metrics": summarize(rows),
                    "changes": {k: v for k, v in rows.items() if old[k] != v},
                }
                for m, rows in variants.items()
            },
        }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
