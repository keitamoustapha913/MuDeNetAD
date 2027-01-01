"""Measure standalone coverage and the cost of replacing archived outlines."""

import json
from pathlib import Path

from normal_parts.live_evaluate import report
from surface_joint_report import baseline, checked


def load(path):
    return json.loads(Path(path).read_text())


def source():
    expected, prior = baseline()
    tables = {}
    for i in range(5):
        row = load(f"surface_joint_{i}.txt")
        name = row[0]
        tables[name] = checked(row, prior[name], expected[name])
    if tables.keys() != prior.keys():
        raise ValueError("Incomplete source")
    return tables


def proposals():
    results = {}
    for i in (0, 1, 3, 4):
        name, rows = load(f"context_weave_transfer_{i}.txt")
        results[name] = rows
    bags = []
    for tag in ("live", "alternate"):
        total, rows = load(f"context_weave_{tag}.txt")
        bags.append([total, {k: v["full"] for k, v in rows.items()}])
    results["screw_bag"] = bags
    return results


def apply(prior, runs, mode):
    if mode not in ("replace", "alone", "empty", "size"):
        raise ValueError("Unknown mode")
    for total, rows in runs:
        if total != len(prior) or not rows.keys() <= prior.keys():
            raise ValueError("Different photo coverage")
        for key, (n, h, p) in rows.items():
            if prior[key][0] != n or not 0 <= h <= min(n, p):
                raise ValueError("Different annotation or invalid counts")
    (_, a), (_, b) = runs
    new = prior.copy()
    if mode == "alone":
        new = {k: [n, 0, 0] for k, (n, _, _) in prior.items()}
    for k, d in a.items():
        if k not in b or not d[2]:
            continue
        if mode == "empty" and prior[k][2]:
            continue
        if (
            mode == "size"
            and prior[k][2]
            and not prior[k][2] / 2 <= d[2] <= 2 * prior[k][2]
        ):
            continue
        new[k] = d
    return new


def differences(before, after):
    changed = [(v, after[k]) for k, v in before.items() if v != after[k]]

    def dice(row):
        n, h, p = row
        return 2 * h / (n + p) if n + p else 1.0

    return (
        len(changed),
        sum(dice(a) < dice(b) for a, b in changed),
        sum(dice(a) > dice(b) for a, b in changed),
        sum(a[1] > b[1] for a, b in changed),
        sum(a[1] > 0 and b[1] == 0 for a, b in changed),
    )


def results(reverse=False):
    tables = source()
    records = proposals()
    if tables.keys() != records.keys():
        raise ValueError("Incomplete transfer")
    if reverse:
        records = {k: rows[::-1] for k, rows in records.items()}
    for mode in ("original", "alone", "empty", "replace", "size"):
        updated = (
            {p: apply(t, records[p], mode) for p, t in tables.items()}
            if mode != "original"
            else tables
        )
        result = report(updated)
        if mode in ("size", "replace"):
            for name in tables:
                yield "changes", mode, name, *differences(tables[name], updated[name])
        for p, groups in (result["products"] | {"all": result["all"]}).items():
            l, s, c = [
                groups[k]
                for k in ("logical_anomalies", "structural_anomalies", "combined")
            ]
            yield (
                mode,
                p,
                l["overlap"],
                s["overlap"],
                c["healthy_alarms"],
                *[
                    round(x, 4)
                    for x in (l["pooled"], s["pooled"], s["mean"], c["pooled"])
                ],
            )


if __name__ == "__main__":
    for reverse in (False, True):
        for row in results(reverse):
            print("alternate" if reverse else "primary", *row)
