"""Audit threshold decisions and compare pixel voting with score averaging."""

import json
import math
import sys
from pathlib import Path

from curved_consensus_audit import records
from normal_parts.live_evaluate import report


def proposals(row, expected, prior, index):
    _, seeds, size, data = row
    if len(seeds) != 3 or len(set(seeds)) != 3 or size != len(expected):
        raise ValueError("Invalid training seeds or coverage")
    if data is None:
        return {}
    limits, healthy, changes = data
    if (
        len(limits) != 4
        or len(healthy) != 4
        or not all(math.isfinite(x) and x > 0 for x in limits)
        or not all(math.isfinite(x) and x >= 0 for x in healthy)
    ):
        raise ValueError("Invalid calibration")
    defective = {k for k in expected if prior[k][0]}
    if not defective <= changes.keys() <= expected:
        raise ValueError("Incomplete or unexpected photos")
    alarms = [0.0] * 4
    chosen = {}
    for k, (ratio, masks) in changes.items():
        n, _, a = prior[k]
        if (
            len(ratio) != 4
            or len(masks) != 5
            or not all(math.isfinite(x) and x >= 0 for x in ratio)
        ):
            raise ValueError("Incomplete scores")
        for i, (actual, hit, area) in enumerate(masks):
            if (
                actual != n
                or not 0 <= hit <= min(actual, area)
                or (i < 4 and (ratio[i] > 1) != (area > 0))
            ):
                raise ValueError("Invalid mask or threshold decision")
            if not n and i < 4:
                alarms[i] = max(alarms[i], ratio[i])
        for col in (1, 2):
            if 2 * masks[4][col] > sum(m[col] for m in masks[:3]):
                raise ValueError("Impossible majority")
        if not a and masks[index][2]:
            chosen[k] = masks[index]
    if any(max(1, a) != max(1, b) for a, b in zip(alarms, healthy, strict=True)):
        raise ValueError("Unreported healthy alarm")
    return chosen


def evaluate(rows):
    baselines = [records(s) for s in (42, 7)]
    if (
        len(rows) != 5
        or {r[0] for r in rows} != set(baselines[0])
        or len({tuple(r[1]) for r in rows}) != 1
    ):
        raise ValueError("Incomplete fit")
    expected = {
        p: {k for k in items if any(not base[p][k][2] for base in baselines)}
        for p, items in baselines[0].items()
    }
    for seed, base in zip((42, 7), baselines, strict=True):
        for i, name in enumerate([*rows[0][1], "average", "vote"]):
            table = {
                r[0]: base[r[0]] | proposals(r, expected[r[0]], base[r[0]], i)
                for r in rows
            }
            result = report(table)
            v = result["all"]["structural_anomalies"]
            yield [
                seed,
                name,
                result["passed"],
                v["pooled"],
                v["mean"],
                v["overlap"],
                v["healthy_alarms"],
            ]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        rows = list(map(json.loads, Path(path).read_text().splitlines()))
        for result in evaluate(rows):
            print(json.dumps(result, allow_nan=False))
