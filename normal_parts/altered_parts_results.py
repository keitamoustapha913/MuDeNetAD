"""Measure the benefit of extending a warning into unusual material."""

import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def replay(old, record):
    limits = np.array(record["limits"])
    if limits.shape != (3,) or not np.isfinite(limits).all() or (limits < 0).any():
        raise ValueError("Invalid normal maxima")
    modes = ("add", "touch", "majority", "confident")
    result = {k: old.copy() for k in modes}
    for key, parts in record["changes"].items():
        t, h, p = old[key]
        hits = shared_hits = shared_area = 0
        for scores, candidate, shared in parts:
            validate(candidate, t)
            validate(shared, t)
            _, a, b = candidate
            _, c, d = shared
            hits += a
            shared_hits += c
            shared_area += d
            if (
                len(scores) != 3
                or not np.isfinite(scores).all()
                or scores[0] <= limits[0]
                or not 0 < scores[1] <= scores[2] <= scores[0]
                or b < 16
                or c > a
                or d - c > b - a
                or shared_hits > h
                or shared_area - shared_hits > p - h
                or hits - shared_hits > t - h
            ):
                raise ValueError("Inconsistent component overlap or confidence")
            for mode, accept in zip(
                modes,
                (
                    True,
                    d > 0,
                    2 * d >= min(p, b) and p > 0,
                    d > 0 and scores[1] > limits[1],
                ),
                strict=True,
            ):
                if accept:
                    _, u, v = result[mode][key]
                    result[mode][key] = [t, u + a - c, v + b - d]
    return result


def evaluate(root):
    base = read(root / "normal_parts_trim_live.json.xz")
    records = read(root / "normal_parts_altered_parts.json.xz")
    if set(records) != {"42", "7"} or records.keys() != base.keys():
        raise ValueError("Incomplete fits")
    result = {}
    for seed, record in records.items():
        old = base[seed]["images"]
        result[seed] = {}
        for mode, rows in replay(old, record).items():
            changed = {k: v for k, v in rows.items() if old[k] != v}
            result[seed][mode] = {"metrics": summarize(rows), "changed": changed}
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
