"""Verify the bounded-growth inspector against the paired boundary experiment."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .color_distance_results import verify_live
from .fragment_progress import summarize_products
from .opening_progress import progress as opening_progress
from .outline_edge_results import replay
from .patch_balance_results import read
from .repair_audit import change


def progress(root):
    opening_progress(root)
    products, _ = verified_rows(root)
    data = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in (
            "opening_live",
            "spatial_tip_live",
            "outline_edges",
            "bounded_growth",
            "growth_live",
        )
    ]
    if any(d.keys() != products.keys() for d in data):
        raise ValueError("Unpaired fits")
    effects = {}
    for s, rows in products.items():
        before = data[0][s]["images"]
        new = replay(before, data[1][s]["images"], data[2][s], data[3][s])["closed_7"]
        verify_live(data[4][s], "mobile", new)
        effects[s] = change(before, new)
        rows["screw_bag"] = new
    result = summarize_products(products)
    result["growth"] = effects
    return result


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
