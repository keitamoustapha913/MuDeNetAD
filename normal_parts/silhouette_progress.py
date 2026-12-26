"""Verify the repeated-object refits and recompute five-product localization."""

import json
from pathlib import Path

from .color_distance_results import verify_live
from .component_completion_results import corrected
from .connection_progress import updated_rows
from .fragment_progress import summarize_products
from .paired_errors import compare
from .patch_balance_results import read
from .repair_audit import change


def verified_rows(root):
    rows = updated_rows(root)
    missing = read(root / "normal_parts_shape_remainder_results.json.xz")
    tint = read(root / "normal_parts_tinted_shape_results.json.xz")
    live = read(root / "normal_parts_silhouette_live.json.xz")
    if not rows.keys() == missing.keys() == tint.keys() == live.keys() == {"42", "7"}:
        raise ValueError("Expected both paired fits")
    changes = {}
    for seed, products in rows.items():
        prior = products["pushpins"]
        expected = corrected(
            prior, [(missing[seed], "0.5_deep"), (tint[seed], "distinct_0.6_0.1")]
        )
        verify_live(live[seed], "repeated", expected)
        products["pushpins"] = expected
        changes[seed] = change(prior, expected)
    return rows, changes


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
