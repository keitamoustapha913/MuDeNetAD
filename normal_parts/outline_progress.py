"""Verify the full texture and extension fits and recompute all five products."""

import json
from pathlib import Path

from .color_distance_results import verify_live
from .component_completion_results import corrected
from .fragment_progress import summarize_products
from .paired_errors import compare
from .patch_balance_results import read
from .profile_progress import verified_rows as baseline
from .repair_audit import change


def verified_rows(root):
    products, _ = baseline(root)
    joint = read(root / "normal_parts_insert_outline_results.json.xz")
    live = read(root / "normal_parts_outline_live.json.xz")
    if not products.keys() == live.keys() == joint.keys():
        raise ValueError("Unpaired outline fits")
    changes = {}
    for seed, rows in products.items():
        prior = rows["pushpins"]
        result = corrected(prior, [(joint[seed], "prefer")])
        verify_live(live[seed], "repeated", result)
        changes[seed] = change(prior, result)
        rows["pushpins"] = result
    return products, changes


def progress(root):
    rows, changes = verified_rows(root)
    report = summarize_products(rows)
    report["changes"] = changes
    report["trays"] = compare(
        {s: p["pushpins"] for s, p in rows.items()}, "structural_anomalies"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
