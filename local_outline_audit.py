"""Measure neural confirmation as a fallback for empty base predictions."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import score
from profile_audit import verify


def confirmed(area, votes, required):
    """Image-level confirmation only. No spatial overlap is implied."""
    return area > 0 and sum(votes) >= required


def compare(base, fine, pairs):
    if set(base) != set(fine) or any(row[0] != base[k][0] for k, row in fine.items()):
        raise ValueError("Reference images or defect areas differ")
    score(fine, "combined")
    result = {}
    for required in range(3):
        proposals = {}
        fallback = base.copy()
        for k, row in fine.items():
            votes = [k in p["local_first"]["alerts"] for p in pairs.values()]
            if confirmed(row[2], votes, required):
                proposals[k] = row
                if base[k][2] == 0:
                    fallback[k] = row
        result[required] = {
            "healthy": sum(row[0] == 0 for row in proposals.values()),
            "recovered": [
                k for k, row in proposals.items() if row[1] and not base[k][1]
            ],
            "fallback_changes": [k for k in proposals if not base[k][2]],
            "fallback_structural": score(fallback, "structural_anomalies"),
        }
    return result


def audit(reference, profiles, outlines):
    verify(reference, profiles)
    pairs = dict(map(json.loads, profiles.read_text().splitlines()))
    runs = list(map(json.loads, outlines.read_text().splitlines()))
    if len(runs) != len(pairs) or set(dict(runs)) != set(pairs):
        raise ValueError("Incomplete or duplicate fine runs")
    base = {k: {} for k in pairs}
    for line in reference.read_text().splitlines()[1:]:
        name, k, *counts = line.split()
        base[name][k] = list(map(int, counts))
    return {name: compare(base[name], run["rows"], pairs[name]) for name, run in runs}


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
