"""Verify the dim-object detector against the cached spatial comparison."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .color_distance_results import verify_live
from .confirmed_dim_results import evaluate
from .density_progress import progress as density_progress
from .dim_conflict_results import policies
from .fragment_progress import summarize_products
from .patch_balance_results import read


def progress(root):
    density_progress(root)
    checks = evaluate(root)
    products, _ = verified_rows(root)
    old, fits, live, material = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in ("trim_live", "confirmed_dim", "dim_live", "density_live")
    ]
    if not products.keys() == live.keys() == old.keys() == material.keys():
        raise ValueError("Unpaired full fits")
    for s, rows in products.items():
        new = policies(old[s]["images"], fits[s]["runs"][s])["disjoint"]
        verify_live(live[s], "mobile", new)
        rows["breakfast_box"] = material[s]["images"]
        rows["screw_bag"] = new
    result = summarize_products(products)
    result["dim"] = {s: checks[s][s] for s in products}
    return result


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
