"""Measure sensitivity of the pushpin result to initialization and individual photos."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .trace_results import verified_rows
from .verified_pair_results import validate


def omission(rows):
    damaged = [v for k, v in rows.items() if k.startswith("structural_anomalies/")]
    clean = [v for k, v in rows.items() if k.startswith("good/")]
    t, h, p = map(sum, zip(*(damaged + clean), strict=True))
    scores = [2 * (h - hit) / (t + p - truth - pred) for truth, hit, pred in damaged]
    return {
        "photos": len(scores),
        "below_or_equal": sum(v <= 0.85 for v in scores),
        "minimum": min(scores) * 100,
        "maximum": max(scores) * 100,
    }


def audit(root):
    products, _ = verified_rows(root)
    records = {s: p["pushpins"] for s, p in products.items()}
    third = read(root / "normal_parts_trace_seed13.json.xz")
    if third["route"] != "repeated" or third["images"].keys() != records["42"].keys():
        raise ValueError("Different route or test photographs")
    for k, row in third["images"].items():
        validate(row, records["42"][k][0])
    records["13"] = third["images"]
    return {
        s: {"metrics": summarize(rows), "leave_one_out": omission(rows)}
        for s, rows in records.items()
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(".")), allow_nan=False))
