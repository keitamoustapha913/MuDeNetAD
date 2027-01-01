"""Find consistent gains and regressions across both boundary fits."""

import json
import sys
from pathlib import Path


def dice(counts):
    n, h, a = counts
    if n <= 0 or not 0 <= h <= min(n, a):
        raise ValueError("Expected a defective image")
    return 200 * h / (n + a)


def classify(prior, variants, method):
    reference = dice(prior)
    changes = [dice(variants[f"{method}_{s}"]) - reference for s in (42, 7)]
    if min(changes) > 0:
        outcome = "gain"
    elif max(changes) < 0:
        outcome = "loss"
    elif not any(changes):
        outcome = "same"
    else:
        outcome = "mixed"
    return outcome, changes


def effects(rows, lines, method):
    products = {p: changes for p, s, changes in rows if s == 42}
    base = {}
    for line in lines:
        p, k, n, _, _, h, a = line.split()
        if (p, k) in base:
            raise ValueError("Duplicate photograph")
        base[p, k] = list(map(int, (n, h, a)))
    if len(products) != len(rows) or set(products) != {p for p, k in base}:
        raise ValueError("Incomplete fits")
    if any((p, k) not in base for p, changes in products.items() for k in changes):
        raise ValueError("Unpaired change")
    groups = {}
    for (p, key), prior in base.items():
        if not prior[0]:
            continue
        group = key.split("/")[0]
        record = groups.setdefault(
            (p, group), {"gain": 0, "loss": 0, "same": 0, "mixed": 0, "deltas": []}
        )
        if key not in products[p]:
            record["same"] += 1
            continue
        outcome, changes = classify(prior, products[p][key], method)
        record[outcome] += 1
        if outcome in ("gain", "loss"):
            record["deltas"].append([key, *changes])
    for (p, g), result in groups.items():
        changes = result.pop("deltas")
        worst = min(
            (v for v in changes if max(v[1:]) < 0),
            key=lambda v: max(v[1:]),
            default=None,
        )
        best = max(
            (v for v in changes if min(v[1:]) > 0),
            key=lambda v: min(v[1:]),
            default=None,
        )
        yield [method, p, g, result, worst, best]


if __name__ == "__main__":
    data = [
        json.loads(line)
        for path in sys.argv[1:]
        for line in Path(path).read_text().splitlines()
    ]
    lines = Path("paired_fresh_42.txt").read_text().splitlines()
    if len(lines) != 1568 or len(data) != 5:
        raise ValueError("Missing comparisons")
    for option in ("joint", "first", "last"):
        for result in effects(data, lines, option):
            print(json.dumps(result, allow_nan=False))
