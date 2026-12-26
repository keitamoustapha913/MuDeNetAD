"""Audit gap trimming and compare against a fixed distance rule."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def replay(old, data, modes):
    result = {f"{m}_{w}": old.copy() for m in modes for w in (4, 8, 12, 16)}
    for k, masks in data.items():
        if masks.keys() - result.keys():
            raise ValueError("Unexpected gap check")
        for m in modes:
            prior = None
            for w in (4, 8, 12, 16):
                name = f"{m}_{w}"
                if name not in masks:
                    if prior is not None or any(x.startswith(m + "_") for x in masks):
                        raise ValueError("Missing growth width")
                    continue
                row = masks[name]
                validate(row, old[k][0])
                subset(row, old[k])
                if not row[2]:
                    raise ValueError("Empty retained support")
                if prior is not None:
                    subset(prior, row)
                result[name][k] = prior = row
    return result


def evaluate(root):
    base = read(root / "normal_parts_trim_live.json.xz")
    rules = read(root / "normal_parts_gap_support.json.xz")
    learned = read(root / "normal_parts_gap_practice.json.xz")
    if set(base) != {"42", "7"} or not rules.keys() == learned.keys() == base.keys():
        raise ValueError("Incomplete fits")
    result = {}
    for seed, record in base.items():
        old = record["images"]
        fixed = replay(old, rules[seed], ("normal", "unit", "spread"))
        neural = replay(
            old, learned[seed]["changes"], ("balanced", "retain95", "retain99")
        )
        result[seed] = {}
        for mode, rows in (fixed | neural).items():
            changed = {k: v for k, v in rows.items() if old[k] != v}
            result[seed][mode] = {
                "metrics": summarize(rows),
                "changed": changed,
                "effect": change(old, rows),
            }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
