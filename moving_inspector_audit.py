"""Verify direct single-image counts against the earlier staged comparison."""

import json
from pathlib import Path

from moving_evidence_audit import load
from moving_excess_audit import audit, replay
from normal_parts.live_evaluate import report


def expected():
    [excess] = load("moving_excess_results.txt")
    list(audit(excess))
    _, runs, table = json.loads(Path("moving_remainder_results.txt").read_text())
    [(product, _, balance)] = load("moving_balance_results.txt")
    [evidence] = [
        r[2][-1] for r in load("moving_evidence_results.txt") if r[0] == product
    ]
    result = {}
    for seed, methods in runs.items():
        missing = set(evidence["rank"][1]) & set(evidence[seed + "_1"][1])
        alerts = (
            missing | set(balance[-1][seed + "_0"][-1]) | set(methods["raw_joint"][1])
        )
        previous = {
            key: pair[1] if key in alerts else [pair[1][0], 0, 0]
            for key, pair in table.items()
        }
        result[seed] = replay(
            previous, excess[-1][seed][1]["confident"][1], "specific", True
        )
    return result


def verify(records, reference):
    if records.keys() != reference.keys() or not records:
        raise ValueError("Missing or unexpected runs")
    for seed, rows in records.items():
        other = reference[seed]
        if rows.keys() != other.keys():
            raise ValueError("Different photo coverage")
        different = [key for key, row in rows.items() if row != other[key]]
        if different:
            raise ValueError(
                f"{seed} differs on {len(different)} photos including {different[:3]}"
            )


if __name__ == "__main__":
    data = json.loads(Path("moving_inspector_results.txt").read_text())
    verify(data, expected())
    for seed, rows in data.items():
        for group, metrics in report({"photos": rows})["all"].items():
            print(
                seed,
                len(rows),
                group,
                *(
                    round(metrics[k], 3)
                    for k in ("pooled", "mean", "overlap", "healthy_alarms")
                ),
            )
