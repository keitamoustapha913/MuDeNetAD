"""Measure overlaid component proposals against the verified combined review."""

import json
from pathlib import Path

from normal_parts.live_evaluate import report
from spill_object import replace
from surface_joint_report import checked
from surface_transfer_joint import baseline


def starting():
    base, old = baseline()
    tables = {}
    for i in range(5):
        row = json.loads(Path(f"surface_joint_{i}.txt").read_text())
        name = row[0]
        if name in tables:
            raise ValueError("Duplicate product")
        tables[name] = checked(row, old[name], base[name])
    return tables


def apply(data, table, mode):
    _product, _seed, (size, r, limit, areas, rows) = data
    if (
        len(table) != size
        or not rows.keys() <= table.keys()
        or not 0 < areas[0] <= areas[1]
        or limit < 0
        or r <= 0
    ):
        raise ValueError("Invalid proposal coverage")
    changes = {}
    for k, (n, h, p) in rows.items():
        a, _, old = table[k]
        if a != n or not 0 <= h <= min(n, p) or not p:
            raise ValueError("Invalid mask counts")
        if replace(areas, old, p, mode):
            changes[k] = rows[k]
    return changes


def metrics(tables, product):
    result = report(tables)
    for group in (result["products"][product], result["all"]):
        yield [
            round(group[k]["pooled"], 5)
            for k in ("logical_anomalies", "structural_anomalies", "combined")
        ] + [round(group["structural_anomalies"]["mean"], 5)]
    yield result["passed"]


if __name__ == "__main__":
    tables = starting()
    for variant in ("", "wide_"):
        for seed in (42, 7, 13, 29):
            data = json.loads(Path(f"spill_object_{variant}{seed}.txt").read_text())
            if data[1] != seed:
                raise ValueError("Wrong seed")
            name = data[0]
            for mode in ("all", "outside", "cross", "large"):
                changes = apply(data, tables[name], mode)
                print(
                    variant or "original",
                    seed,
                    mode,
                    sorted(changes),
                    *metrics(tables | {name: tables[name] | changes}, name),
                )
