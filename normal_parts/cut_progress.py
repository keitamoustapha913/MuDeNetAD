"""Reconcile virtual-cut predictions with the complete repeated-object pipeline."""

import json
from pathlib import Path

from .color_distance_results import verify_live
from .fragment_progress import summarize_products
from .logical_scan_results import summarize
from .paired_errors import compare
from .patch_balance_results import read
from .region_repair_results import inspect
from .repair_audit import change
from .silhouette_progress import verified_rows as baseline


def refine(previous, missing, tint, cut, mode):
    for record in (missing, tint, cut):
        inspect(previous, record)
    result = previous.copy()
    for key, (truth, masks) in cut["images"].items():
        if "0.5_deep" not in missing["images"][key][1]:
            continue
        if "distinct_0.6_0.1" in tint["images"][key][1]:
            continue
        if mode in masks:
            result[key] = [truth, *masks[mode]]
    return result


def verified_rows(root):
    products, _ = baseline(root)
    missing, tint, cut, live = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in (
            "shape_remainder_results",
            "tinted_shape_results",
            "cut_shape_results",
            "cut_live",
        )
    ]
    if not products.keys() == cut.keys() == live.keys():
        raise ValueError("Unpaired virtual-cut fits")
    changes = {}
    controls = {}
    for seed, rows in products.items():
        prior = rows["pushpins"]
        controls[seed] = {}
        for mode in ("0.0_1", "0.15_0", "0.3_1", "0.15_1"):
            result = refine(prior, missing[seed], tint[seed], cut[seed], mode)
            controls[seed][mode] = summarize(result)["structural_anomalies"]
            if mode == "0.15_1":
                verify_live(live[seed], "repeated", result)
                rows["pushpins"] = result
                changes[seed] = change(prior, result)
    return products, changes, controls


def progress(root):
    rows, changes, controls = verified_rows(root)
    report = summarize_products(rows)
    report["changes"] = changes
    report["controls"] = controls
    report["trays"] = compare(
        {s: p["pushpins"] for s, p in rows.items()}, "structural_anomalies"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
