"""Audit expansion after measuring intersection over union of two outlines."""

import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def replay(old, record):
    levels = record["levels"]
    if (
        set(levels) != {"zero", "rare", "tail"}
        or levels["zero"] != 0
        or levels["rare"] > levels["tail"]
        or not np.isfinite(list(levels.values())).all()
    ):
        raise ValueError("Invalid normal levels")
    modes = {"third": (1, 3), "half": (1, 2), "two_thirds": (2, 3)}
    result = {f"{level}_{rule}": old.copy() for level in levels for rule in modes}
    for key, changes in record["changes"].items():
        t, h, p = old[key]
        for level, parts in changes.items():
            overlap = 0
            for shared, total, row in parts:
                validate(row, t)
                _, hits, area = row
                overlap += shared
                if (
                    type(shared) is not int
                    or shared <= 0
                    or 3 * shared < total
                    or overlap > p
                    or area != total
                    or area <= p
                    or not 0 <= hits - h <= area - p
                ):
                    raise ValueError("Invalid outline overlap")
                for name, (a, b) in modes.items():
                    if b * shared >= a * total:
                        rows = result[f"{level}_{name}"]
                        _, u, v = rows[key]
                        rows[key] = [t, u + hits - h, v + area - p]
                        validate(rows[key], t)
    return result


def evaluate(root):
    base = read(root / "normal_parts_trim_live.json.xz")
    records = read(root / "normal_parts_outline_consent.json.xz")
    if set(records) != {"42", "7"} or records.keys() != base.keys():
        raise ValueError("Incomplete fits")
    extra = read(root / "normal_parts_outline_extra.json.xz")
    if set(extra) != {"13", "31"}:
        raise ValueError("Missing extra training starts")
    result = {}
    for seed, record in (records | extra).items():
        prior = {"13": "42", "31": "7"}.get(seed, seed)
        old = base[prior]["images"]
        result[seed] = {}
        for mode, rows in replay(old, record).items():
            changed = {k: v for k, v in rows.items() if old[k] != v}
            result[seed][mode] = {"metrics": summarize(rows), "changed": changed}
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
