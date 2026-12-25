"""Audit per-image overlaps against the earlier logical scans."""

import argparse
import json
from pathlib import Path

from .linked_scan_results import metrics as union_metrics


def metrics(rows, method):
    """A transfer mask can replace a broad alarm, so overlap need not grow."""
    if method not in ("outside", "contrast", "transfer", "consensus"):
        return union_metrics(rows, method)
    counts = union_metrics(
        {key: {**item, "prior": [0, 0]} for key, item in rows.items()}, method
    )
    changes = []
    for key, item in rows.items():
        if key.startswith("logical_anomalies/"):
            h, p = item["inventory"]
            a, b = item[method]
            t = item["truth"]
            changes.append(a * (p + t) - h * (b + t))
    counts.update(
        improved=sum(v > 0 for v in changes), worse=sum(v < 0 for v in changes)
    )
    return counts


def methods(record):
    yield from ("prior", "origin", "mixture", "variable", "open", "strict", "inventory")
    if "expected" in record:
        yield from ("outside", "contrast", "transfer", "consensus")


def verify(root, records):
    linked, mobile = [
        json.loads((root / f"normal_parts_{name}_scan_results.json").read_text())
        for name in ("linked", "mobile")
    ]
    if records.keys() != linked.keys():
        raise ValueError("Incomplete product coverage")
    for name, runs in records.items():
        if runs.keys() != linked[name].keys():
            raise ValueError("Unexpected seeds")
        for seed, record in runs.items():
            score = record["reliability"]
            rows = record["images"]
            if not 0 <= score <= 1 or bool(rows) != (score > 0.9):
                raise ValueError("Invalid normal validation gate")
            if not rows:
                continue
            if record["route"] == "spatial":
                earlier, key = linked[name][seed], "path"
            else:
                earlier, key = mobile[name][seed]["images"], "ranked"
            if earlier.keys() != rows.keys():
                raise ValueError("Different image set")
            for image, row in rows.items():
                previous = earlier[image]
                if (
                    row["truth"] != previous["truth"]
                    or row["area"] != previous["area"]
                    or row["prior"] != previous[key]
                ):
                    raise ValueError("Earlier counts changed at " + image)
                for method, base in (
                    ("origin", "prior"),
                    ("mixture", "origin"),
                    ("variable", "origin"),
                    ("open", "origin"),
                    ("strict", "origin"),
                    ("inventory", "origin"),
                ):
                    h, p = row[base]
                    a, b = row[method]
                    if not 0 <= a - h <= b - p:
                        raise ValueError("Impossible addition at " + image)
            for method in methods(record):
                metrics(rows, method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    records = json.loads(args.archive.read_text())
    verify(args.root, records)
    for name, runs in records.items():
        for seed, record in runs.items():
            print(name, seed, "validation", round(record["reliability"], 4))
            if record["images"]:
                for key in methods(record):
                    print(name, seed, key, metrics(record["images"], key))
