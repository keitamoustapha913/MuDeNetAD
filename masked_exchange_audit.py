"""Summarize within-group reconstruction and synthetic exchange alarms."""

import json
import math
import sys
from pathlib import Path


def summarize(areas, rows, healthy, margin):
    if not rows or (not margin and len(rows) != sum(a > 0 for a in areas)):
        raise ValueError("Missing groups")
    total = sum(areas)
    for k, row in rows.items():
        area = row["area"]
        if (
            not 0 <= int(k) < len(areas)
            or area != areas[int(k)]
            or not 0 < row["visible"] <= total - area
            or (not margin and row["visible"] != total - area)
        ):
            raise ValueError("Invalid visible support")
        for field in ["real", "shuffled", "mean", "cutoff"]:
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError("Invalid error")
        if any(
            not 0 <= row[field] <= healthy
            for field in ["normal_alarms", "exchange_alarms"]
        ):
            raise ValueError("Alarm count outside trial range")

    def weighted(key):
        return sum(row[key] * row["area"] for row in rows.values())

    return {
        "groups": len(rows),
        "trials": len(rows) * healthy,
        "vs_mean": 100 * (1 - weighted("real") / weighted("mean")),
        "vs_shuffle": 100 * (1 - weighted("real") / weighted("shuffled")),
        "normal": sum(row["normal_alarms"] for row in rows.values()),
        "exchanged": sum(row["exchange_alarms"] for row in rows.values()),
    }


def audit(pool, exchange):
    def load(path):
        records = list(map(json.loads, path.read_text().splitlines()))
        if len(dict(records)) != len(records):
            raise ValueError("Duplicate product")
        return dict(records)

    expected = load(pool)
    runs = load(exchange)
    if set(expected) != set(runs):
        raise ValueError("Incomplete exchange study")
    results = {}
    for product, run in runs.items():
        healthy = expected[product]["results"]["42"]["dense"]["combined"]["healthy"]
        if healthy != run["healthy"] or set(run["trials"]) != {"42", "7"}:
            raise ValueError("Invalid test coverage")
        results[product] = {}
        for seed, measurements in run["trials"].items():
            if set(measurements) != {"0", "2"}:
                raise ValueError("Missing margin")
            areas = expected[product]["validation"][seed]["areas"]
            results[product][seed] = {
                m: summarize(areas, r, healthy, int(m)) for m, r in measurements.items()
            }
    return results


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
