"""Reproduce the original hidden-region comparison and verify growth invariants."""

import json
import sys
from pathlib import Path

from masked_inventory_audit import summarize


def verify(rows, reference):
    old = {(r[0], r[1]): r for r in reference}
    if len(old) != len(reference) or len(rows) != len(old):
        raise ValueError("Incomplete controls")
    for row in rows:
        prior = old[row[0], row[1]]
        if (
            row[:5] != prior[:5]
            or row[5][0] != prior[5][1]
            or row[6]["context"] != prior[6]["context"]
        ):
            raise ValueError("Context predictions changed")
        for method in ("context", "excess"):
            a, b = (
                row[6][name]
                for name in (
                    method,
                    "grown" if method == "context" else method + "_grown",
                )
            )
            for group, x in a.items():
                y = b[group]
                if any(x[i] != y[i] for i in [0, 1, 5, 6, 8]) or any(
                    x[i] > y[i] for i in [2, 3, 4]
                ):
                    raise ValueError("Growth removed pixels or changed alarms")


if __name__ == "__main__":
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    reference = list(
        map(json.loads, Path("masked_inventory_results.txt").read_text().splitlines())
    )
    verify(rows, reference)
    lines = Path("paired_fresh_42.txt").read_text().splitlines()
    for result in summarize(
        rows, lines, methods=("context", "grown", "excess", "excess_grown", "region")
    ):
        print(json.dumps(result, allow_nan=False))
