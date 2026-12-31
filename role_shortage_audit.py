"""Measure the effect of replacing only warnings with partially observed inventory."""

import sys
from pathlib import Path

from travel_audit import records, replay

METHODS = {"nearest", "neural", "unoccupied", "trim", "observed"}


def evaluate(products, seed, lines):
    if any((v["42"] is None) != (v["7"] is None) for v in products.values()):
        raise ValueError("Inconsistent discovery between runs")
    return replay(products, seed, lines, methods=METHODS)


if __name__ == "__main__":
    products = records(sys.argv[1])
    for seed in [42, 7]:
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired report")
        for method, (effects, r) in sorted(evaluate(products, seed, lines).items()):
            logical = r["products"]["breakfast_box"]["logical_anomalies"]
            print(
                seed,
                method,
                effects,
                r["passed"],
                round(logical["pooled"], 4),
                round(logical["mean"], 3),
                [round(v["pooled"], 4) for v in r["all"].values()],
            )
