"""Verify the material fallback and recalculate five-product performance."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .color_distance_results import verify_live
from .density_mass_results import evaluate, variants
from .fragment_progress import summarize_products
from .patch_balance_results import read
from .repair_audit import change
from .trim_progress import progress as trim_progress


def progress(root):
    trim_progress(root)
    evaluate(root)
    products, _ = verified_rows(root)
    mobile = read(root / "normal_parts_trim_live.json.xz")
    fits = read(root / "normal_parts_density_mass.json.xz")
    live = read(root / "normal_parts_density_live.json.xz")
    if not products.keys() == live.keys() == mobile.keys():
        raise ValueError("Missing complete fits")
    effects = {}
    for s, rows in products.items():
        old = rows["breakfast_box"]
        new = variants(old, fits[s])["3_both_0.5"]
        verify_live(live[s], "material", new)
        effects[s] = change(old, new)
        rows["breakfast_box"] = new
        rows["screw_bag"] = mobile[s]["images"]
    result = summarize_products(products)
    result["density"] = effects
    return result


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
