"""Verify the mobile opening fallback and recompute the full five-product table."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .color_distance_results import verify_live
from .fragment_progress import summarize_products
from .opening_results import check, replay
from .patch_balance_results import read
from .repair_audit import change
from .tip_progress import progress as tip_progress


def progress(root):
    tip_progress(root)
    check(root)
    products, _ = verified_rows(root)
    old = read(root / "normal_parts_spatial_tip_live.json.xz")
    current = read(root / "normal_parts_opening_live.json.xz")
    evidence = read(root / "normal_parts_opening_evidence.json.xz")
    if not products.keys() == old.keys() == current.keys():
        raise ValueError("Unpaired fits")
    effects = {}
    for s, rows in products.items():
        before = old[s]["images"]
        new = replay(before, evidence[s], "majority_max")
        verify_live(current[s], "mobile", new)
        effects[s] = change(before, new)
        rows["screw_bag"] = new
    result = summarize_products(products)
    result["opening"] = effects
    return result


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
