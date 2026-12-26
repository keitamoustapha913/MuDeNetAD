"""Check the full paired review against changes identified on earlier masks."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .axis_witness_results import evaluate
from .color_distance_results import verify_live
from .fragment_progress import summarize_products
from .patch_balance_results import read
from .protected_results import progress as previous
from .protected_results import records
from .repair_audit import change


def progress(root):
    previous(root)
    products, _ = verified_rows(root)
    old = records(root)
    reference = evaluate(root)
    live = read(root / "normal_parts_axis_review_live.json.xz")
    material = read(root / "normal_parts_density_live.json.xz")
    if (
        not products.keys()
        == live.keys()
        == old.keys()
        == material.keys()
        == reference.keys()
    ):
        raise ValueError("Unpaired fits")
    checks = {}
    for s, rows in products.items():
        prior = old[s]["images"]
        expected = prior | reference[s]["review"]["changes"]
        verify_live(live[s], "mobile", expected)
        bags = live[s]["images"]
        checks[s] = {
            "changed": {k: [prior[k], r] for k, r in bags.items() if prior[k] != r},
            "effect": change(prior, bags),
        }
        rows["breakfast_box"] = material[s]["images"]
        rows["screw_bag"] = bags
    return summarize_products(products) | {"review": checks}


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
