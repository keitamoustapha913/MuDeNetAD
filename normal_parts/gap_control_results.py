"""Recount all simulated cuts, including cases with no initial warning."""

import json
from pathlib import Path

import numpy as np

from .outline_edge_results import subset
from .patch_balance_results import read
from .verified_pair_results import validate


def summarize(trials):
    modes = ("original", "fixed", "balanced", "retain95", "retain99")
    if len(trials) != 120:
        raise ValueError("Incomplete simulation")
    for record in trials:
        if set(record) != set(modes):
            raise ValueError("Missing method")
        ref = record["original"]
        for row in record.values():
            validate(row, ref[0])
            subset(row, ref)
    result = {}
    for mode in modes:
        t, h, p = np.array([row[mode] for row in trials]).T
        result[mode] = {
            "pooled": float(200 * h.sum() / (t + p).sum()),
            "mean": float(np.mean(200 * h / (t + p).clip(1))),
            "misses": int((h == 0).sum()),
            "hits": int(h.sum()),
            "extra": int((p - h).sum()),
        }
    return result


def evaluate(root):
    data = read(root / "normal_parts_gap_control.json.xz")
    if set(data) != {"42", "7"} or [r["original"] for r in data["42"]] != [
        r["original"] for r in data["7"]
    ]:
        raise ValueError("Different simulation")
    return {k: summarize(v) for k, v in data.items()}


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
