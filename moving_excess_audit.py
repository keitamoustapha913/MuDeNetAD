"""Recount surplus localization with and without replacing regional warnings."""

import json
from pathlib import Path

from moving_evidence_audit import load
from moving_remainder_audit import compare
from normal_parts.live_evaluate import report


def replay(previous, changes, outline, replace):
    if not changes.keys() <= previous.keys():
        raise ValueError("Unexpected photo")
    records = previous.copy()
    for key, options in changes.items():
        if set(options) != {"last", "all", "type", "specific"}:
            raise ValueError("Incomplete comparison")
        n, h, a = options[outline]
        if n != previous[key][0] or not 0 <= h <= min(n, a):
            raise ValueError("Annotation mismatch")
        if replace or not previous[key][-1]:
            records[key] = [n, h, a]
    return records


def audit(result):
    product, n, k, nv, size, runs = result
    rem = json.loads(Path("moving_remainder_results.txt").read_text())
    reference = {r[0]: r[3:] for r in compare(rem) if r[1:3] == ["raw_joint", "free"]}
    _, raw, table = rem
    [(p, count, row)] = load("moving_balance_results.txt")
    [(name, total, source)] = [
        r for r in load("moving_evidence_results.txt") if r[2] is not None
    ]
    if not (
        p == name == product
        and n == count == total
        and row[:4] == source[:4]
        and [k, nv, size] == [row[0], row[2], len(table)]
        and runs.keys() == reference.keys()
    ):
        raise ValueError("Incompatible runs")
    alarms = source[-1]
    for seed, (expected, methods) in runs.items():
        if expected != [round(x) for x in row[-1][seed + "_0"][0]] or set(methods) != {
            "rank",
            "validation",
            "confident",
        }:
            raise ValueError("Inventory mismatch")
        for mode, origin in [("rank", "rank"), ("validation", seed + "_0")]:
            threshold, alerts = methods[mode]
            if threshold != alarms[origin][0][1] or set(alerts) != set(
                alarms[origin][2]
            ):
                raise ValueError("Different candidates")
        if (
            methods["confident"][0] != max(0.5, methods["validation"][0])
            or not methods["confident"][1].keys() <= methods["validation"][1].keys()
        ):
            raise ValueError("Confidence filter mismatch")
        active = (
            (set(alarms["rank"][1]) & set(alarms[seed + "_1"][1]))
            | set(row[-1][seed + "_0"][-1])
            | set(raw[seed]["raw_joint"][1])
        )
        previous = {
            key: pair[1] if key in active else [pair[1][0], 0, 0]
            for key, pair in table.items()
        }
        for name, (_, changes) in methods.items():
            for outline in ("last", "all", "type", "specific"):
                for replace in (False, True):
                    records = replay(previous, changes, outline, replace)
                    logical, physical, combined = report({product: records})[
                        "all"
                    ].values()
                    yield [
                        seed,
                        name,
                        outline,
                        "replace" if replace else "empty",
                        logical["overlap"],
                        physical["overlap"],
                        combined["healthy_alarms"],
                        *[
                            round(x, 3)
                            for x in (
                                logical["pooled"],
                                logical["mean"],
                                combined["pooled"],
                                combined["mean"],
                            )
                        ],
                    ]


if __name__ == "__main__":
    for row in audit(json.loads(Path("moving_excess_results.txt").read_text())):
        print(*row)
