"""Measure what part counts recover when a regional composition model stays silent."""

from pathlib import Path

import numpy as np

from .shared_residual_count import Inventory
from .shared_residual_repair import Repair
from .shared_residual_sets_report import run


def inventories(roots):
    rows = {}

    def audit(prefix, values):
        name, seed, _ = prefix.split()
        rows[name, int(seed)] = {
            k: values[k] for k in ("count", "mix", "prior", "baseline", "complete")
        }

    old = Path("shared_residual_repair_results.txt").read_text().splitlines()
    compact = Path("shared_part_mix_results.txt").read_text().splitlines()
    for line in run(
        roots, Inventory, audit=audit, review=Repair, compact_controls=True
    ):
        key = line.split()[3]
        if key in ("count", "mix"):
            check = line.replace(" count ", " prior ").replace(" mix ", " complete ")
            if check not in compact:
                raise ValueError(f"Compact baseline changed: {line}")
        elif line not in old:
            raise ValueError(f"Inventory baseline changed: {line}")
    return rows


def first(*rows):
    # A nonempty mask is the only decision signal. Never look at overlap.
    return next((row for row in rows if row[3] > 0), rows[-1])


def route(regional, parts):
    if parts is None:
        return {"regional": regional, "inventory_first": regional}
    result = {"regional": regional}
    for key, candidates in parts.items():
        pairs = list(zip(regional, candidates, strict=True))
        if any(tuple(a[:2]) != tuple(b[:2]) for a, b in pairs):
            raise ValueError("Mismatched photos")
        result[key] = [first(b, a) for a, b in pairs]
    result["regional_first"] = [
        first(a, b) for a, b in zip(regional, parts["complete"], strict=True)
    ]
    result["inventory_only"] = parts["complete"]
    result["inventory_first"] = result.pop("complete")
    return result


def changes(before, after):
    missed = recovered = actual = correct = lost = extra = 0
    for a, b in zip(before, after, strict=True):
        if a[0] == "good":
            extra += int(a[3] == 0 and b[3] > 0)
        if a[0] != "logical_anomalies":
            continue
        if a[2] == 0:
            missed += 1
            recovered += int(b[2] > 0)
            actual += int(a[1])
            correct += int(b[2])
        elif not b[2]:
            lost += 1
    return missed, recovered, actual, correct, lost, extra


def describe_rows(prefix, rows):
    from .shared_pigment_report import recount

    for name, group in rows.items():
        avg = np.mean(
            [
                200 * h / (a + p)
                for label, a, h, p in group
                if label == "logical_anomalies"
            ]
        )
        yield f"{prefix} {name} {recount(group)} {avg:.3f}"
        yield f"{prefix} {name} change " + " ".join(
            map(str, changes(rows["regional"], group))
        )
