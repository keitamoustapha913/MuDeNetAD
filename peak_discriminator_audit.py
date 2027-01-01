"""Measure the effect of filling only empty predictions in paired exports."""

import json
from pathlib import Path

from normal_parts.live_evaluate import report


def replay(products, lines, *, methods=frozenset({"position", "42", "7", "both"})):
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
    import argparse

    from tile_reliability_check import empty

    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--counterpart", action="store_true")
    modes.add_argument("--memory", action="store_true")
    parser.add_argument("results", type=Path)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    methods = (
        {"position", "peer", "reference", "joint"}
        if args.counterpart
        else {"position", "42", "7", "both"}
    )
    if args.memory:
        methods = {"position", "raw", "42", "7"}
    records = list(map(json.loads, args.results.read_text().splitlines()))
    products = dict(records)
    keys = {(p, k) for p, r in products.items() for k in r["rows"]}
    if len(records) != 5 or len(products) != 5 or keys != empty():
        raise ValueError("Incomplete proposals")
    for path in args.paths:
        lines = Path(path).read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired evaluation")
        for method, result in sorted(replay(products, lines, methods=methods).items()):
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
