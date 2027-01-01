"""Audit whether the two masks disagree spatially before replacement."""

import json
import sys
from pathlib import Path

from joint_inspector_audit import audit


def verify(prior, options):
    n, h, a = prior
    new, hit, size = options["larger"]
    if new != n or not 0 < a < size:
        raise ValueError("Invalid replacement")
    if options["disjoint"] == prior:
        expected = prior
    elif options["disjoint"] == options["larger"]:
        expected = [n, h + hit, a + size]
    else:
        raise ValueError("Unexpected alternative")
    if options["union"] != expected:
        raise ValueError("Inconsistent conflict union")


def compare(data, lines, seed):
    baseline = {}
    for line in lines:
        p, k, n, _, _, h, a = line.split()
        baseline.setdefault(p, {})[k] = list(map(int, (n, h, a)))
    for p, s, changes in data:
        if s != seed:
            raise ValueError("Unexpected fit")
        for key, options in changes.items():
            verify(baseline[p][key], options)
    for name in ("larger", "disjoint", "union"):
        rows = [
            [
                p,
                s,
                len(baseline[p]),
                {
                    k: options[name]
                    for k, options in changes.items()
                    if options[name] != baseline[p][k]
                },
            ]
            for p, s, changes in data
        ]
        before, after, effects = audit(rows, lines, seed)
        yield name, before, after, effects


if __name__ == "__main__":
    data = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    seed = data[0][1]
    lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
    if len(lines) != 1568 or len(data) != 5:
        raise ValueError("Incomplete evaluation")
    for name, before, after, effects in compare(data, lines, seed):
        print(name, effects, after["passed"])
        for r in (before, after):
            score = r["all"]["structural_anomalies"]
            print(*(score[k] for k in ("pooled", "mean", "overlap", "healthy_alarms")))
