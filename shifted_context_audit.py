"""Test translated patch confirmation and replay only previously empty masks."""

import json
import sys
from pathlib import Path

import numpy as np

from dense_rescue_audit import audit as check_dense
from normal_parts.live_evaluate import score
from shifted_context import limits


def votes(distances, calibration):
    values = np.asarray(distances)
    if values.shape != (3,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid reference distances")
    passed = values > calibration
    return {
        "5": passed[0],
        "9": passed[1],
        "17": passed[2],
        "majority": passed.sum() >= 2,
        "all": passed.all(),
    }


def evaluate(base, dense, run):
    cutoff, extended = limits(run["valid"])
    if set(run["rows"]) != set(dense["rows"]):
        raise ValueError("Invalid candidate coverage")
    updates = {mode: {} for mode in votes(cutoff, cutoff)}
    updates["extended"] = {}
    for k, (area, dist) in run["rows"].items():
        counts = dense["rows"][k]["context"][1]
        if area != counts[2]:
            raise ValueError("Dense prediction changed")
        decisions = votes(dist, cutoff)
        decisions["extended"] = np.all(np.asarray(dist) > extended)
        for mode, active in decisions.items():
            if active:
                updates[mode][k] = counts
    return {
        mode: {
            "changes": changed,
            "metrics": {
                g: score(base | changed, g)
                for g in ("logical_anomalies", "structural_anomalies", "combined")
            },
        }
        for mode, changed in updates.items()
    }


def audit(reference, dense, results):
    check_dense(reference, dense)
    base = {}
    for line in reference.read_text().splitlines()[1:]:
        name, k, *counts = line.split()
        base.setdefault(name, {})[k] = list(map(int, counts))
    fields = dict(map(json.loads, dense.read_text().splitlines()))
    runs = list(map(json.loads, results.read_text().splitlines()))
    if len(runs) != len(base) or set(dict(runs)) != set(base):
        raise ValueError("Incomplete or duplicate product list")
    return {name: evaluate(base[name], fields[name], run) for name, run in runs}


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
