"""Summarize diagnostic ranking bounds and check the prior partition ceiling."""

import json
import math
import sys
from pathlib import Path
from statistics import mean

from group_capacity_audit import audit as check_capacity


def summarize(rows, reference):
    methods = {
        "any_geometry",
        "any_neighbors",
        "matched_geometry",
        "matched_neighbors",
        "residual",
        "oracle",
    }
    if set(reference) != set(rows):
        raise ValueError("Incomplete diagnostic coverage")
    for key, trial in rows.items():
        limit = reference[key][0][0][1]
        if (
            set(trial) != methods
            or not math.isclose(limit, trial["oracle"], abs_tol=1e-8)
            or any(not 0 <= value <= limit + 1e-8 for value in trial.values())
        ):
            raise ValueError("Invalid ranking bound")
    out = {}
    for group in ["logical_anomalies", "structural_anomalies"]:
        selected = [v for k, v in rows.items() if k.startswith(group + "/")]
        out[group] = {
            key: mean(row[key] for row in selected) for key in sorted(methods)
        }
    return out


def audit(reference, capacity, ranks):
    check_capacity(reference, capacity)
    limits = dict(map(json.loads, capacity.read_text().splitlines()))
    runs = list(map(json.loads, ranks.read_text().splitlines()))
    if len(runs) != len(limits) or set(dict(runs)) != set(limits):
        raise ValueError("Missing or repeated product")
    return {name: summarize(rows, limits[name]) for name, rows in runs}


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
