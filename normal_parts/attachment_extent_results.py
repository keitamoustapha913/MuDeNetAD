"""Measure local attachment directions with and without paired length context."""

import json
import lzma
import sys
from pathlib import Path

from .attachment_extent import confirmed
from .filament_results import pooled, products, replay
from .independent_results import brief
from .substance_results import read, summarize
from .verified_pair_results import validate


def revise(rows, record, method, policy):
    if record["count"] != len(rows):
        raise ValueError("Different test coverage")
    out = rows.copy()
    for key, (reverse, old, new, options) in record["images"].items():
        t, _h, p = rows[key]
        for counts in options.values():
            validate(counts, t)
        if method not in options:
            continue
        if policy == "always" or reverse or (policy == "silent" and not p):
            out[key] = options[method]
    return out


def paired(rows, first, second):
    if first["seed"] == second["seed"] or any(
        rec["count"] != len(rows) for rec in (first, second)
    ):
        raise ValueError("Need distinct fits on the same images")
    tolerance = max(first["tolerance"], second["tolerance"])
    out = rows.copy()
    for key, item in first["images"].items():
        other = second["images"].get(key)
        if confirmed(item, other, tolerance, rows[key][2] > 0):
            for row in (item, other):
                validate(row[3]["joint"], rows[key][0])
            out[key] = item[3]["joint"]
    return out


def describe(rows):
    report = summarize(rows)
    logical = report["logical_anomalies"]
    return [*brief(report), round(logical["mean"], 3), logical["misses"]]


def compare(records):
    saved = read(Path("normal_parts_filament.json.xz"))
    for start in [42, 1042]:
        previous = {
            name: replay(rows, saved[name], "confident")
            for name, rows in products(start).items()
        }
        rows = previous["screw_bag"]
        print("base", start, describe(rows), describe(pooled(previous)))
        for a, b in (("42", "7"), ("7", "42"), ("13", "31"), ("31", "13")):
            if a not in records or b not in records:
                continue
            corrected = paired(rows, records[a], records[b])
            print(
                "confirmed",
                start,
                a,
                b,
                describe(corrected),
                describe(pooled(previous | {"screw_bag": corrected})),
                [k for k in rows if corrected[k] != rows[k]],
            )
        for s, record in records.items():
            for policy in ("always", "reversal", "silent"):
                for method in ("original", "alone", "rule", "joint"):
                    revised = revise(rows, record, method, policy)
                    changed = [k for k in rows if revised[k] != rows[k]]
                    print(
                        start,
                        s,
                        policy,
                        method,
                        describe(revised),
                        len(changed),
                        changed if len(changed) < 7 else "",
                    )
                    if method == "joint" and policy != "always":
                        print(
                            "five", describe(pooled(previous | {"screw_bag": revised}))
                        )


if __name__ == "__main__":
    path = Path("normal_parts_attachment_extent.json.xz")
    if len(sys.argv) > 1:
        records = {
            str(rec["seed"]): rec for rec in (read(Path(p)) for p in sys.argv[1:])
        }
        compare(records)
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
    else:
        compare(read(path))
