"""Audit isolated link decisions and compare masks to the prior logical scan."""

import argparse
import json
from pathlib import Path

from .linked_scan_results import metrics

METHODS = (
    "routed",
    "specific",
    "supplement",
    "fallback",
    "repair",
    "hybrid",
    "confirmed",
)


def compare(rows, details, *, exclude_full=False):
    events = details.get("images", {})
    if not events.keys() <= rows.keys():
        raise ValueError("Unknown image in link results")
    updated = {}
    for key, row in rows.items():
        event = events.get(key, {}).get("paired")
        base = row["routed"]
        if not event:
            if any(row[field] != base for field in METHODS):
                raise ValueError("Changed mask without a local conflict")
        else:
            kind, h, p = event
            if row["specific"] != [h, p] or row["fallback"] != (
                base if base[1] else [h, p]
            ):
                raise ValueError("Local mask does not match the independent check")
            for field in ("specific", "routed"):
                old_h, old_p = row[field]
                new_h, new_p = row["supplement"]
                if not 0 <= new_h - old_h <= new_p - old_p:
                    raise ValueError("Impossible local union")
            if kind == "identity" and row["repair"] != row["hybrid"]:
                raise ValueError("Inconsistent identity repair")
        updated[key] = {**row, "prior": base}
    return {m: metrics(updated, m, exclude_full=exclude_full) for m in METHODS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("links", type=Path)
    parser.add_argument("--exclude-full", action="store_true")
    args = parser.parse_args()
    links = json.loads(args.links.read_text())
    for name, runs in json.loads(args.archive.read_text()).items():
        for seed, rows in runs.items():
            results = compare(rows, links[name][seed], exclude_full=args.exclude_full)
            for method, stats in results.items():
                print(name, seed, method, stats)
