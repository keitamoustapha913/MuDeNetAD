"""Audit whether the next bottleneck is peak generation or selection."""

import json
import sys
from pathlib import Path


def summarize(rows, baselines):
    empty = set()
    for lines in baselines:
        keys = set()
        for line in lines:
            p, k, _, _, _, _, pred = line.split()
            if (p, k) in keys:
                raise ValueError("Repeated photograph")
            keys.add((p, k))
            if int(pred) == 0:
                empty.add((p, k))
        if len(keys) != 1568:
            raise ValueError("Incomplete paired export")
    expected = {(p, k) for p, k in empty if not k.startswith("good/")}
    if len(rows) != 5 or {r[0] for r in rows} != {p for p, k in empty}:
        raise ValueError("Missing or repeated product")
    if {(p, k) for p, _, _, cases in rows for k in cases} != expected:
        raise ValueError("Different empty photographs")
    names = set(rows[0][1])
    totals = {name: [0, 0, 0, 0] for name in sorted(names)}
    coverage = {}
    for p, limits, alarms, cases in rows:
        if set(limits) != names or set(alarms) != names:
            raise ValueError("Missing response")
        for name, value in alarms.items():
            totals[name][3] += value
        for key, hits in cases.items():
            coverage[p, key] = min((v[0] for v in hits.values()), default=None)
            for name, (rank, score, alert) in hits.items():
                if not 1 <= rank <= 8 or alert != (score > limits[name]):
                    raise ValueError("Invalid rank or alert")
                totals[name][0] += int(rank == 1)
                totals[name][1] += 1
                totals[name][2] += int(alert)
    return totals, coverage


if __name__ == "__main__":
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    totals, coverage = summarize(
        rows, [Path(f"paired_fresh_{s}.txt").read_text().splitlines() for s in (42, 7)]
    )
    for name, counts in totals.items():
        print(name, *counts)
    for (product, key), rank in sorted(coverage.items()):
        print(product, key, rank)
