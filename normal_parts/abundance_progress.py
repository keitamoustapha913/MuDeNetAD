"""Recompute the five-product table, checking the two integrated mobile fits."""

import json
from pathlib import Path

from .abundance_results import compare
from .color_distance_results import verify_live
from .fragment_progress import summarize_products
from .patch_balance_results import read
from .trace_results import verified_rows as baseline


def verified_rows(root):
    products, _ = baseline(root)
    previous = read(root / "normal_parts_fragment_search_live.json.xz")
    current = read(root / "normal_parts_abundance_live.json.xz")
    palette = read(root / "normal_parts_palette_live.json.xz")
    comparison = compare(root, current)
    if products.keys() != current.keys():
        raise ValueError("Mismatched composition fits")
    for seed, rows in products.items():
        verify_live(previous[seed], "mobile", rows["screw_bag"])
        verify_live(palette[seed], "repeated", rows["pushpins"])
        rows["screw_bag"] = current[seed]["images"]
    return products, comparison


def progress(root):
    products, comparison = verified_rows(root)
    report = summarize_products(products)
    report["bags"] = comparison
    return report


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
