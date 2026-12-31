"""Score proposed extensions without changing the paired inspector."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report


def compare(data, lines, *, extra=()):
    product, _, updates = data
    methods = ("prior", "dilate", "half", "strict", *extra)
    tables = {k: {} for k in methods}
    effects = {k: {} for k in methods}
    seen = set()
    for line in lines:
        p, key, n, _, _, h, a = line.split()
        if p != product:
            continue
        if key in seen:
            raise ValueError("Duplicate reference")
        seen.add(key)
        n, h, a = map(int, (n, h, a))
        if key in updates and (a == 0 or set(updates[key]) != set(methods[1:])):
            raise ValueError("Invalid replacement")
        for method in methods:
            row = updates.get(key, {}).get(method, [n, h, a])
            if row[0] != n or row[1] < h or row[1] - h > row[2] - a:
                raise ValueError("Invalid extension")
            tables[method][key] = row
            delta = row[1] * (n + a) - h * (n + row[2])
            if delta:
                g = key.split("/")[0]
                effects[method].setdefault(g, [0, 0])[int(delta > 0)] += 1
    if not set(updates) <= seen:
        raise ValueError("Unpaired key")
    return {
        k: (report({product: rows})["all"], effects[k]) for k, rows in tables.items()
    }


if __name__ == "__main__":
    for data in map(json.loads, sys.stdin):
        product, seed, _ = data
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        for method, (metrics, changes) in compare(data, lines).items():
            print(
                product,
                seed,
                method,
                [
                    (round(g["pooled"], 4), round(g["mean"], 4))
                    for g in metrics.values()
                ],
                changes,
            )
