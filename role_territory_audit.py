"""Audit predicted area, overlap, and changes for partial inventory warnings."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report

METHODS = {"original", "fixed", "current", "network", "sample", "possible"}


def replay(products, seed, lines, methods=METHODS):
    data = {name: {} for name in methods}
    changes = {name: {} for name in methods}
    pending = {
        (p, key): m
        for p, r in products.items()
        if r[str(seed)] is not None
        for key, m in r[str(seed)][3].items()
    }
    seen = set()
    for line in lines:
        p, k, n, _, _, h, a = line.split()
        if (p, k) in seen:
            raise ValueError("Duplicate reference")
        seen.add((p, k))
        base = list(map(int, (n, h, a)))
        options = pending.pop((p, k), None)
        if options is not None and (
            set(options) != methods or options["original"] != base or base[2] == 0
        ):
            raise ValueError("Unmatched original warning")
        for name in methods:
            row = options[name] if options else base
            if (
                row[0] != base[0]
                or row[1] < base[1]
                or row[1] - base[1] > row[2] - base[2]
            ):
                raise ValueError("Invalid expansion")
            data[name].setdefault(p, {})[k] = row
            if row != base:
                delta = row[1] * (base[0] + base[2]) - base[1] * (row[0] + row[2])
                changes[name][p + "/" + k] = int(delta > 0) - int(delta < 0)
    if pending or set(products) != set(data["original"]):
        raise ValueError("Missing comparisons")
    return {name: (changes[name], report(records)) for name, records in data.items()}


def main(path, methods=METHODS):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    if len(rows) != 5 or len(dict(rows)) != 5:
        raise ValueError("Need five products")
    for seed in [42, 7]:
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired report")
        for m, (changes, r) in sorted(replay(dict(rows), seed, lines, methods).items()):
            logical = r["products"]["breakfast_box"]["logical_anomalies"]
            print(
                seed,
                m,
                len(changes),
                sum(v < 0 for v in changes.values()),
                r["passed"],
                round(logical["pooled"], 4),
                round(logical["mean"], 3),
                [round(v["pooled"], 4) for v in r["all"].values()],
            )


if __name__ == "__main__":
    main(sys.argv[1])
