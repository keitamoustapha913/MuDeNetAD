"""Diagnostic upper bounds with perfect repairs. These use truth only in evaluation."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def bounds(rows):
    for row in rows.values():
        validate(row, row[0])
    groups = {
        "silent": lambda t, h, p: t and not p,
        "missed": lambda t, h, p: t and not h,
        "false_alarms": lambda t, h, p: not t and p,
        "overlapping": lambda t, h, p: h,
    }
    result = {}
    for name, pick in groups.items():
        fixed = {
            k: [t, t, t] if pick(t, h, p) else [t, h, p]
            for k, (t, h, p) in rows.items()
        }
        result[name] = summarize(fixed)["structural_anomalies"]["dice"]
    return result


def evaluate(root):
    records = read(root / "normal_parts_opening_live.json.xz")
    if set(records) != {"42", "7"}:
        raise ValueError("Missing complete inspectors")
    a, b = [r["images"] for r in records.values()]
    if {k: r[0] for k, r in a.items()} != {k: r[0] for k, r in b.items()}:
        raise ValueError("Different test photos or truth counts")
    result = {seed: bounds(r["images"]) for seed, r in records.items()}
    # At given Dice d, choosing the largest 2*hits - d*prediction for
    # each photo maximizes the margin over that score. Iterate to equality.
    d = 0.0
    for _ in range(len(a) + 2):
        best = {k: max((a[k], b[k]), key=lambda r: 2 * r[1] - d * r[2]) for k in a}
        score = summarize(best)["structural_anomalies"]["dice"]
        if score == 100 * d or abs(score - 100 * d) < 1e-10:
            result["perfect_choice"] = score
            return result
        d = score / 100
    raise ValueError("Unresolved mask choice")


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
