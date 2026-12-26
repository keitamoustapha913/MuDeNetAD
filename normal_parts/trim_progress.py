"""Measure the inventory safeguard, neural start sensitivity and integrated counts."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .color_distance_results import verify_live
from .fragment_progress import summarize_products
from .growth_progress import progress as growth_progress
from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def combine(prior, grown, trim, composition, *, guard=True):
    if not prior.keys() == grown.keys() == trim.keys() == composition.keys():
        raise ValueError("Unpaired predictions")
    rows = {}
    for k, row in prior.items():
        for data in (grown, trim, composition):
            validate(data[k], row[0])
        subset(trim[k], row)
        subset(row, grown[k])
        if guard and composition[k][2]:
            rows[k] = grown[k]
        else:
            # Added pixels lie outside the original. Removed pixels lie inside.
            rows[k] = [
                a + b - c for a, b, c in zip(grown[k], trim[k], row, strict=True)
            ]
            validate(rows[k], row[0])
    return rows


def progress(root):
    growth_progress(root)
    products, _ = verified_rows(root)
    old, growth, fits, current, opening = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in (
            "spatial_tip_live",
            "growth_live",
            "trim_stability",
            "trim_live",
            "opening_live",
        )
    ]
    composition = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    if any(
        d.keys() != products.keys()
        for d in (old, growth, fits, current, opening, composition)
    ):
        raise ValueError("Unpaired inspectors")
    effects = {}
    for seed, rows in products.items():
        base = old[seed]["images"]
        grown = growth[seed]["images"]
        count = composition[seed]["screw_bag"]
        if count["route"] != "mobile" or set(fits[seed]) != {"42", "7", "13", "31"}:
            raise ValueError("Missing mobile fits")
        effects[seed] = {}
        for start, trim in fits[seed].items():
            new = combine(base, grown, trim, count["images"])
            effects[seed][start] = {
                "scores": summarize(new),
                "effect": change(grown, new),
            }
            if seed == start:
                verify_live(current[seed], "mobile", new)
                effects[seed]["unprotected"] = summarize(
                    combine(base, grown, trim, count["images"], guard=False)
                )
                effects[seed]["vs_opening"] = change(opening[seed]["images"], new)
                rows["screw_bag"] = new
    result = summarize_products(products)
    result["trim"] = effects
    return result


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
