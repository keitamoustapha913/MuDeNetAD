"""Separate region choice, calibration, and the cost of healthy alarms."""

import json
import math
from pathlib import Path


def reference():
    products = {}
    for seed in (42, 7):
        for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
            p, k, n, _, _, _, a = line.split()
            if int(a) == 0:
                rows = products.setdefault(p, {})
                if rows.setdefault(k, int(n)) != int(n):
                    raise ValueError("Different annotations")
    return products


def compare(row, expected, index):
    product, seed, total, rules, healthy, details = row
    actual = {k: n for k, n in expected.items() if not k.startswith("good/")}
    if (
        total != len(expected)
        or details.keys() != actual.keys()
        or len(healthy) + len(details) != total
    ):
        raise ValueError("Incomplete coverage")
    limit = rules[index][1]
    normal = [v[index] for v in healthy]
    if not all(math.isfinite(x) and x >= 0 for x in [limit, *normal]):
        raise ValueError("Invalid normal score")
    overlaps = {}
    alarms = []
    for k, options in details.items():
        value, (n, h, p) = options[index]
        if (
            n != actual[k]
            or not 0 <= h <= min(n, p)
            or value < 0
            or not math.isfinite(value)
        ):
            raise ValueError("Invalid prediction")
        if value > limit:
            alarms.append(k)
        if h:
            overlaps[k] = [
                round(200 * h / (n + p), 3),
                sum(x >= value for x in normal),
                value > limit,
            ]
    return [
        product,
        seed,
        index,
        len(normal),
        sum(x > limit for x in normal),
        len(details),
        len(alarms),
        len(set(alarms) & overlaps.keys()),
        overlaps,
    ]


def audit(seed, rows):
    expected = reference()
    if (
        len(rows) != len(expected)
        or {r[0] for r in rows} != expected.keys()
        or any(r[1] != seed for r in rows)
    ):
        raise ValueError("Wrong collections or fit")
    for row in rows:
        for i in range(2):
            yield compare(row, expected[row[0]], i)


if __name__ == "__main__":
    for seed in (42, 7):
        rows = list(
            map(
                json.loads,
                Path(f"material_likelihood_{seed}.txt").read_text().splitlines(),
            )
        )
        for result in audit(seed, rows):
            print(*result)
