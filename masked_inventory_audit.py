"""Reconcile each collection and pool actual, overlapping and predicted pixels."""

import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(rows, lines, *, methods=("site", "context", "difference")):
    reference = defaultdict(dict)
    for line in lines:
        product, key, n, *_ = line.split()
        if key in reference[product]:
            raise ValueError("Repeated photo")
        reference[product][key] = int(n)
    seeds = {row[1] for row in rows}
    pairs = {(p, s) for p in reference for s in seeds}
    if {(r[0], r[1]) for r in rows} != pairs or len(rows) != len(pairs):
        raise ValueError("Incomplete fits")
    sums = defaultdict(lambda: [0.0] * 9)
    for p, s, _, _, _, _, scores in rows:
        expected = reference[p]
        if set(scores) != set(methods):
            raise ValueError("Incomplete controls")
        for method, groups in scores.items():
            if set(groups) != {"logical_anomalies", "structural_anomalies", "combined"}:
                raise ValueError("Missing category")
            for g, row in groups.items():
                n, actual, hit, area, located, healthy, alarms, mean, peaks = row
                truth = [
                    v
                    for k, v in expected.items()
                    if v and (g == "combined" or k.startswith(g + "/"))
                ]
                if (n, actual, healthy) != (
                    len(truth),
                    sum(truth),
                    len(expected) - sum(v > 0 for v in expected.values()),
                ):
                    raise ValueError("Different annotations")
                if not (
                    0 <= hit <= min(actual, area)
                    and 0 <= located <= min(n, hit)
                    and 0 <= alarms <= healthy
                    and 0 <= mean <= 100
                    and 0 <= peaks <= n
                ):
                    raise ValueError("Impossible counts")
                total = sums[s, method, g]
                for i, x in enumerate(row):
                    total[i] += x * n if i == 7 else x
            logical, physical, combined = (
                groups[k]
                for k in ("logical_anomalies", "structural_anomalies", "combined")
            )
            if any(
                logical[i] + physical[i] != combined[i] for i in (0, 1, 2, 4, 8)
            ) or any(
                logical[i] != physical[i] or logical[i] != combined[i] for i in (5, 6)
            ):
                raise ValueError("Inconsistent totals")
            normal_area = logical[3] + physical[3] - combined[3]
            if normal_area < combined[6] or bool(normal_area) != bool(combined[6]):
                raise ValueError("Invalid healthy area")
    for (s, m, g), (n, actual, h, a, overlap, healthy, alarms, dice, peak) in sorted(
        sums.items()
    ):
        yield [
            s,
            m,
            g,
            round(200 * h / (actual + a), 3),
            round(dice / n, 3),
            int(overlap),
            int(peak),
            int(alarms),
        ]


if __name__ == "__main__":
    data = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    lines = Path("paired_fresh_42.txt").read_text().splitlines()
    if len(lines) != 1568 or len(data) != 10 or {row[1] for row in data} != {42, 7}:
        raise ValueError("Incomplete five-product run")
    for result in summarize(data, lines):
        print(json.dumps(result, allow_nan=False))
