"""Verify the integrated end-location correction on top of neural outline growth."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .color_distance_results import verify_live
from .extension_progress import progress as extended
from .fragment_progress import summarize_products
from .free_end_results import replay
from .local_trace_results import compare
from .patch_balance_results import read
from .repair_audit import change
from .tip_memory_results import evaluate


def progress(root):
    extended(root)
    evaluate(root)
    products, _ = verified_rows(root)
    previous = read(root / "normal_parts_extension_live.json.xz")
    current = read(root / "normal_parts_spatial_tip_live.json.xz")
    predictions = read(root / "normal_parts_tip_memory_pose.json.xz")
    if not products.keys() == previous.keys() == current.keys() == predictions.keys():
        raise ValueError("Unpaired fits")
    effects = {}
    for s, rows in products.items():
        old = previous[s]["images"]
        new = replay(old, predictions[s]["images"], "hull")
        verify_live(current[s], "mobile", new)
        effects[s] = {
            "changed": compare(old, new),
            "effect": change(rows["screw_bag"], new),
        }
        rows["screw_bag"] = new
    report = summarize_products(products)
    report["bags"] = effects
    return report


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
