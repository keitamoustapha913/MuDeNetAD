"""Measure the effect of filling only empty predictions in paired exports."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report


def replay(products, lines):
    methods = {"position", "42", "7", "both"}
    collections = {method: {} for method in methods | {"original"}}
    seen = set()
    for line in lines:
        product, key, n, _, _, h, p = line.split()
        if (product, key) in seen:
            raise ValueError("Duplicate photograph")
        seen.add((product, key))
        base = list(map(int, (n, h, p)))
        candidates = {} if base[2] else products[product]["rows"][key]
        if candidates.keys() - methods or any(
            v[0] != base[0] or v[2] <= 0 for v in candidates.values()
        ):
            raise ValueError("Invalid proposal")
        for method, records in collections.items():
            records.setdefault(product, {})[key] = candidates.get(method, base)
    if {p for p, k in seen} != set(products) or any(
        (p, k) not in seen for p, r in products.items() for k in r["rows"]
    ):
        raise ValueError("Unexpected product or image")
    return {method: report(records) for method, records in collections.items()}


if __name__ == "__main__":
    from tile_reliability_check import empty

    records = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    products = dict(records)
    keys = {(p, k) for p, r in products.items() for k in r["rows"]}
    if len(records) != 5 or len(products) != 5 or keys != empty():
        raise ValueError("Incomplete proposals")
    for path in sys.argv[2:]:
        lines = Path(path).read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired evaluation")
        for method, result in sorted(replay(products, lines).items()):
            s = result["all"]["structural_anomalies"]
            print(
                path,
                method,
                result["passed"],
                s["overlap"],
                s["healthy_alarms"],
                round(s["pooled"], 5),
                round(s["mean"], 5),
            )
