"""Recompute the cost and missed opportunities of the empty-mask review."""

import json
import math
import sys
from pathlib import Path

from normal_parts.live_evaluate import score


def evaluate(base, run):
    keys = {k for k, v in base.items() if not v[2]}
    if set(run["rows"]) != keys:
        raise ValueError("Missing or unexpected empty prediction")
    methods = {"local", "context", "joint"}
    if set(run["limits"]) != methods or not all(
        math.isfinite(x) and x > 0 for x in run["limits"].values()
    ):
        raise ValueError("Invalid normal calibration")
    result = {}
    for method in sorted(methods):
        updated = base.copy()
        summary = {
            "accepted": [],
            "rejected_overlap": [],
            "wrong_region": [],
            "ranks": {},
        }
        for key, row in run["rows"].items():
            if set(row) != methods:
                raise ValueError("Missing control")
            peak, counts, rank, inside = row[method]
            n, h, p = counts
            if (
                n != base[key][0]
                or not 0 <= h <= min(p, n)
                or not math.isfinite(peak)
                or peak < 0
            ):
                raise ValueError("Bad candidate record")
            if n:
                if not isinstance(rank, int) or rank < 1 or not 0 <= inside <= peak:
                    raise ValueError("Invalid diagnostic")
                summary["ranks"][key] = rank
                if not h:
                    summary["wrong_region"].append(key)
                elif peak <= 1:
                    summary["rejected_overlap"].append(key)
            elif rank is not None or inside is not None:
                raise ValueError("Unexpected healthy annotation")
            if peak > 1:
                updated[key] = counts
                summary["accepted"].append(key)
        summary["metrics"] = {
            g: score(updated, g)
            for g in ("logical_anomalies", "structural_anomalies", "combined")
        }
        result[method] = summary
    return result


def audit(reference, results):
    base = {}
    lines = reference.read_text().splitlines()
    for line in lines[1:]:
        name, k, *counts = line.split()
        group = base.setdefault(name, {})
        if k in group:
            raise ValueError("Duplicate reference")
        group[k] = list(map(int, counts))
    rows = list(map(json.loads, results.read_text().splitlines()))
    if (
        len(rows) != len(base)
        or set(dict(rows)) != set(base)
        or set(json.loads(lines[0])["products"]) != set(base)
    ):
        raise ValueError("Incomplete or duplicate product list")
    return {name: evaluate(base[name], run) for name, run in rows}


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
