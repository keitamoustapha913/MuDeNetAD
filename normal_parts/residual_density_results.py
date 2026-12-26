"""Test whether unusual background patches improve the existing detector."""

import json
from math import isfinite
from pathlib import Path

from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .verified_pair_results import validate


def replay(old, record):
    limits = record["limits"]
    if set(limits) != {"0.95", "0.99", "0.995"} or any(
        not isfinite(t) or not isfinite(m) or m < 0 for t, m in limits.values()
    ):
        raise ValueError("Invalid normal limits")
    result = {
        f"{q}_{shape}_{rule}": old.copy()
        for q in limits
        for shape in ("hull", "free")
        for rule in ("silent", "touch", "half", "replace")
    }
    for k, options in record["changes"].items():
        t, h, p = old[k]
        for q, (mass, full, free) in options.items():
            if not isfinite(mass) or mass <= limits[q][1]:
                raise ValueError("Uncalibrated proposal")
            for shape, (proposal, shared) in zip(
                ("hull", "free"), (full, free), strict=True
            ):
                validate(proposal, t)
                validate(shared, t)
                subset(shared, proposal)
                subset(shared, old[k])
                _, a, b = proposal
                _, c, d = shared
                union = [t, h + a - c, p + b - d]
                validate(union, t)
                if not p:
                    result[f"{q}_{shape}_silent"][k] = proposal
                if d:
                    result[f"{q}_{shape}_touch"][k] = union
                    if 2 * d >= min(p, b):
                        result[f"{q}_{shape}_half"][k] = union
                result[f"{q}_{shape}_replace"][k] = proposal
            for small, big in zip(free, full, strict=True):
                subset(small, big)
    return result


def evaluate(root):
    records = read(root / "normal_parts_residual_density.json.xz")
    base = read(root / "normal_parts_trim_live.json.xz")
    if set(records) != {"42", "7"} or records.keys() != base.keys():
        raise ValueError("Missing complete comparison")
    result = {}
    for s, record in records.items():
        old = base[s]["images"]
        result[s] = {
            m: {
                "metrics": summarize(rows),
                "changed": {k: v for k, v in rows.items() if old[k] != v},
            }
            for m, rows in replay(old, record).items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
