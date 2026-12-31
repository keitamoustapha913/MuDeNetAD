"""Audit conditional support predictions and the area-only decision on complete exports."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report


def records(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    if len(rows) != 5 or len(dict(rows)) != 5:
        raise ValueError("Expected five collections")
    return dict(rows)


def compare(old, new, seed):
    if old.keys() != new.keys():
        raise ValueError("Missing collection")
    for p, r in old.items():
        if r is None:
            if new[p] != {"42": None}:
                raise ValueError("Unexpected model")
            continue
        limits, rows = new[p][str(seed)][1:]
        if limits != r[str(seed)]["levels"]:
            raise ValueError("Different calibration")
        for key, methods in r[str(seed)]["rows"].items():
            if any(rows[key][k] != v for k, v in methods.items()):
                raise ValueError("Changed support prediction")


def replay(products, seed, lines, *, methods=None):
    pending = {
        (p, k): v
        for p, r in products.items()
        if r["42"] is not None
        for k, v in r[str(seed)][2].items()
    }
    if methods is None:
        methods = {"0", "0.001", "0.01", "0.05", "exterior"}
    collections = {m: {} for m in methods | {"baseline"}}
    effects = {m: [0, 0, 0] for m in methods | {"baseline"}}
    seen = set()
    for line in lines:
        p, k, n, _, _, h, a = line.split()
        if (p, k) in seen:
            raise ValueError("Duplicate reference")
        seen.add((p, k))
        base = list(map(int, (n, h, a)))
        options = pending.pop((p, k), None)
        if options is not None and (not base[2] or set(options) != methods):
            raise ValueError("Invalid replacement")
        for m, table in collections.items():
            row = options.get(m, base) if options else base
            if row[0] != base[0]:
                raise ValueError("Different annotations")
            table.setdefault(p, {})[k] = row
            if options:
                delta = row[1] * (base[0] + base[2]) - base[1] * (row[0] + row[2])
                effects[m][1 + int(delta > 0) - int(delta < 0)] += 1
    if pending or set(products) != set(collections["baseline"]):
        raise ValueError("Unpaired records")
    return {m: (effects[m], report(table)) for m, table in collections.items()}


if __name__ == "__main__":
    old, new = map(records, sys.argv[1:])
    for seed in (42, 7):
        compare(old, new, seed)
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired report")
        for m, (effects, r) in sorted(replay(new, seed, lines).items()):
            bag = r["products"]["screw_bag"]["logical_anomalies"]
            print(
                seed,
                m,
                effects,
                r["passed"],
                round(bag["pooled"], 4),
                round(bag["mean"], 3),
                [round(v["pooled"], 4) for v in r["all"].values()],
            )
