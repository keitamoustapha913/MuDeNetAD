"""Audit complementary end checks and the separate thick-object refinement."""

import json
from pathlib import Path

from .color_distance_results import verify_live
from .cut_progress import verified_rows as baseline
from .fragment_progress import summarize_products
from .logical_scan_results import summarize
from .paired_errors import compare
from .patch_balance_results import read
from .profile_inspector import CHECKS
from .region_repair_results import inspect
from .repair_audit import change


def fallback(prior, profile, modes):
    inspect(prior, profile)
    result = prior.copy()
    for key, (truth, masks) in profile["images"].items():
        if not prior[key][2]:
            for mode in modes:
                if mode in masks:
                    result[key] = [truth, *masks[mode]]
                    break
    return result


def candidates(prior, profile, width):
    result = fallback(prior, profile, CHECKS)
    inspect(prior, width)
    final = result.copy()
    # The independent thickness archive has exactly one consensus proposal.
    # Check its acceptance against actual integrated predictions separately.
    for key, (truth, masks) in width["images"].items():
        if "agreement_0.7" in masks:
            final[key] = [truth, *masks["agreement_0.7"]]
    return result, final


def verified_rows(root):
    products, _, _ = baseline(root)
    profile = read(root / "normal_parts_end_profile.json.xz")
    width = read(root / "normal_parts_part_thickness.json.xz")
    live = read(root / "normal_parts_profile_live.json.xz")
    if products.keys() != live.keys():
        raise ValueError("Unpaired profile fits")
    changes = {}
    for seed, rows in products.items():
        prior = rows["pushpins"]
        ends, final = candidates(prior, profile, width)
        verify_live(live[seed], "repeated", final)
        controls = {}
        for name, checks in (
            ("orientation", ("orientation_all_2",)),
            ("prefix", ("prefix_all_2",)),
            ("paired", ("paired_all_2",)),
            ("points", CHECKS[2:]),
            ("rims", CHECKS[:2]),
            ("validation", tuple(k.replace("_all_", "_validation_") for k in CHECKS)),
            ("all", CHECKS),
        ):
            controls[name] = summarize(fallback(prior, profile, checks))
        changes[seed] = {
            "controls": controls,
            "ends": change(prior, ends),
            "thickness": change(ends, final),
            "total": change(prior, final),
        }
        rows["pushpins"] = final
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
