"""Reconcile extended mobile fits and carry forward verified unchanged routes."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .color_distance_results import verify_live
from .fragment_progress import summarize_products
from .patch_balance_results import read
from .prompt_extension_results import evaluate


def progress(root):
    products, _ = verified_rows(root)
    reports = evaluate(root)
    live = read(root / "normal_parts_extension_live.json.xz")
    earlier = read(root / "normal_parts_linked_main.json.xz")
    stages = read(root / "normal_parts_prompt_extension.json.xz")
    if not products.keys() == live.keys() == earlier.keys() == stages.keys():
        raise ValueError("Unpaired fits")
    for s, rows in products.items():
        verify_live(earlier[s], "repeated", rows["pushpins"])
        old = rows["screw_bag"]
        choice = f"{s}_0.75"
        expected = {k: v[choice] if v else old[k] for k, v in stages[s].items()}
        verify_live(live[s], "mobile", expected)
        rows["screw_bag"] = expected
    result = summarize_products(products)
    for s in products:
        if result[s]["screw_bag"] != reports[s][f"{s}_0.75"]["scores"]:
            raise ValueError("Inconsistent totals")
    return result


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
