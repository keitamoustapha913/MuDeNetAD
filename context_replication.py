"""Reconcile fresh single-policy changes with archived multi-policy measurements."""

import json
import sys
from pathlib import Path

from context_disagreement_audit import verify
from joint_inspector_audit import audit


def merge(fresh, archived, lines, seed):
    baseline = {}
    for line in lines:
        p, k, n, _, _, h, a = line.split()
        baseline.setdefault(p, {})[k] = list(map(int, (n, h, a)))
    rows = list(fresh)
    for p, s, changes in archived:
        selected = {}
        for key, options in changes.items():
            previous = baseline[p][key]
            verify(previous, options)
            if options["disjoint"] != previous:
                selected[key] = options["disjoint"]
        rows.append([p, s, len(baseline[p]), selected])
    return audit(rows, lines, seed)


if __name__ == "__main__":

    def load(path):
        return list(map(json.loads, Path(path).read_text().splitlines()))

    fresh = load(sys.argv[1])
    archived = load(sys.argv[2])
    lines = Path("paired_fresh_7.txt").read_text().splitlines()
    if len(fresh) != 3 or len(archived) != 2 or len(lines) != 1568:
        raise ValueError("Incomplete replication")
    before, after, effects = merge(fresh, archived, lines, 7)
    print(effects, after["passed"])
    for result in (before, after):
        for group, v in result["all"].items():
            print(
                group, *(v[k] for k in ("pooled", "mean", "overlap", "healthy_alarms"))
            )
