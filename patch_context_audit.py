"""Audit fine proposal verification without selecting by test annotations."""

import json
import sys
from pathlib import Path

import numpy as np

from patch_context import prefer_candidate


def accept(scores, quantile):
    valid = np.array(scores["valid"])
    if valid.ndim != 1 or valid.size < 2 or not np.isfinite(valid).all():
        raise ValueError("Invalid normal calibration")
    cutoff = np.quantile(valid, quantile)
    if not np.isfinite(list(scores["test"].values())).all():
        raise ValueError("Invalid score")
    return {k for k, value in scores["test"].items() if value > cutoff}


def compare(base, fine, run):
    if set(base) != set(fine) or any(
        row[0] != base[k][0] or not 0 <= row[1] <= min(row[0], row[2])
        for k, row in fine.items()
    ):
        raise ValueError("Invalid fine counts")
    if run["areas"] != {k: v[2] for k, v in fine.items()}:
        raise ValueError("Candidate areas changed")
    scores = run["scores"]
    expected = {f"{seed}_{c}" for seed in [42, 7] for c in [0, 1]}
    keys = {k for k, row in fine.items() if row[2]}
    if set(scores) != expected or any(
        set(row["test"]) != keys for row in scores.values()
    ):
        raise ValueError("Missing candidate scores or model")
    out = {}
    for q in [0.95, 1.0]:
        selections = {name: accept(row, q) for name, row in scores.items()}
        for c in [0, 1]:
            selections[f"both_{c}"] = selections[f"42_{c}"] & selections[f"7_{c}"]
        for name, selected in selections.items():
            out[f"{q}_{name}"] = {
                "healthy": sum(fine[k][0] == 0 for k in selected),
                "logical": sum(
                    k.startswith("logical_anomalies/") and fine[k][1] > 0
                    for k in selected
                ),
                "structural": sum(
                    k.startswith("structural_anomalies/") and fine[k][1] > 0
                    for k in selected
                ),
                "recovered": sorted(
                    k for k in selected if not base[k][1] and fine[k][1]
                ),
                "fallback": sorted(k for k in selected if not base[k][2]),
                "review": sorted(
                    k
                    for k in selected
                    if prefer_candidate(base[k][2], fine[k][2], True)
                ),
            }
    from normal_parts.live_evaluate import score

    updated = base.copy()
    for k in out["0.95_both_1"]["review"]:
        updated[k] = fine[k]
    out["review_metrics"] = {
        g: score(updated, g)
        for g in ("logical_anomalies", "structural_anomalies", "combined")
    }
    return out


def audit(reference, outlines, results):
    base = {}
    for line in reference.read_text().splitlines()[1:]:
        name, k, *counts = line.split()
        base.setdefault(name, {})[k] = list(map(int, counts))

    def runs(path):
        rows = list(map(json.loads, path.read_text().splitlines()))
        if len(rows) != len(base) or set(dict(rows)) != set(base):
            raise ValueError("Incomplete or duplicate product list")
        return dict(rows)

    fine = runs(outlines)
    measured = runs(results)
    return {k: compare(v, fine[k]["rows"], measured[k]) for k, v in base.items()}


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
