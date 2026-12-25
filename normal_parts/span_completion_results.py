"""Recount missing-part controls with the preceding profile scan as baseline."""

import argparse
import json
from pathlib import Path

from .linked_scan_results import metrics

METHODS = ("profile", "tip", "permuted", "partner", "vacant")


def compare(records, *, exclude_full=False):
    selected = {}
    for key, row in records.items():
        if row["vacant"] not in (row["partner"], row["profile"]):
            raise ValueError(f"Unexplained mask change at {key}")
        selected[key] = {**row, "prior": row["profile"]}
    return {
        method: metrics(selected, method, exclude_full=exclude_full)
        for method in METHODS
    }


def missing(records):
    # This slice is for retrospective evaluation only.
    return {
        key: records[key]
        for key in (f"logical_anomalies/{i:03}" for i in range(35, 47))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for seed, rows in json.loads(args.archive.read_text())[
        "splicing_connectors"
    ].items():
        subset = missing(rows)
        full = compare(rows)
        local = compare(rows, exclude_full=True)
        cases = compare(subset)
        for method in METHODS:
            excess = sum(row[method][1] - row[method][0] for row in subset.values())
            print(
                seed,
                method,
                full[method],
                "without whole frames",
                local[method],
                "missing attachment",
                cases[method],
                "excess pixels",
                excess,
            )
