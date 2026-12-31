"""Recompute both complete paired reports after replacing confirmed counts."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report


def replay(products, seed, lines):
    methods = ("region", "inside", "exclude", "both")
    data = {name: {} for name in methods}
    effects = {name: [0, 0, 0] for name in methods}
    pending = {
        (p, k): v
        for p, r in products.items()
        if r is not None
        for k, v in r[2][str(seed)].items()
    }
    seen = set()
    for line in lines:
        product, key, n, _, _, h, a = line.split()
        if (product, key) in seen:
            raise ValueError("Duplicate baseline")
        seen.add((product, key))
        base = list(map(int, (n, h, a)))
        changes = pending.pop((product, key), None)
        if changes is not None and (
            changes["region"] != base or not base[2] or set(changes) != set(methods)
        ):
            raise ValueError("Region differs from integrated baseline")
        for method in methods:
            row = base if changes is None else changes[method]
            if (
                row[0] != base[0]
                or row[1] > base[1]
                or row[2] > base[2]
                or base[1] - row[1] > base[2] - row[2]
            ):
                raise ValueError("Non-subset counts")
            data[method].setdefault(product, {})[key] = row
            if changes:
                diff = row[1] * (base[0] + base[2]) - base[1] * (row[0] + row[2])
                effects[method][1 + int(diff > 0) - int(diff < 0)] += 1
    if pending or set(products) != set(data["region"]):
        raise ValueError("Unpaired records")
    return {name: (effects[name], report(records)) for name, records in data.items()}


if __name__ == "__main__":
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    if len(rows) != 5 or len(dict(rows)) != 5:
        raise ValueError("Need five products")
    for seed in [42, 7]:
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired report")
        for k, (changes, r) in replay(dict(rows), seed, lines).items():
            print(seed, k, changes, r["passed"])
            for p in (r["products"]["screw_bag"], r["all"]):
                print(
                    [
                        (round(v["pooled"], 4), round(v["mean"], 3), v["overlap"])
                        for v in p.values()
                    ]
                )
