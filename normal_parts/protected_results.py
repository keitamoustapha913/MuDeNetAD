"""Reconcile protected predictions with verified growth and gap experiments."""

import argparse
import json
from pathlib import Path

from .abundance_progress import verified_rows
from .consent_progress import progress as previous
from .fragment_progress import summarize_products
from .outline_edge_results import subset
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate
from .warning_cache import verified_masks


def replay(before, expanded, trimmed):
    if not before.keys() == expanded.keys() == trimmed.keys():
        raise ValueError("Unpaired predictions")
    result = {}
    for key, old in before.items():
        new, cut = expanded[key], trimmed[key]
        for row in (old, new, cut):
            validate(row, old[0])
        subset(old, new)
        subset(cut, new)
        result[key] = new if new[2] > old[2] else cut
    return result


def records(root):
    stages = [
        read(root / f"normal_parts_{name}_live.json.xz")
        for name in ("finish", "consent", "gap")
    ]
    if any(set(stage) != {"42", "7"} for stage in stages):
        raise ValueError("Missing complete runs")
    return {
        s: {
            "route": "mobile",
            "images": replay(*(stage[s]["images"] for stage in stages)),
        }
        for s in ("42", "7")
    }


def progress(root, dataset=None, folder=None):
    previous(root, include_trim=True)
    products, _ = verified_rows(root)
    material = read(root / "normal_parts_density_live.json.xz")
    earlier = read(root / "normal_parts_gap_live.json.xz")
    report = {}
    for seed, record in records(root).items():
        if dataset is not None:
            for _ in verified_masks(dataset, folder, seed, record):
                pass
        bags = record["images"]
        old = earlier[seed]["images"]
        report[seed] = {
            "changed": [k for k in bags if bags[k] != old[k]],
            "effect": change(old, bags),
        }
        products[seed]["breakfast_box"] = material[seed]["images"]
        products[seed]["screw_bag"] = bags
    return summarize_products(products) | {
        "protection": report,
        "checked_cache": dataset is not None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", nargs=2, type=Path, metavar=("ROOT", "CACHE"))
    print(
        json.dumps(
            progress(Path("."), *(parser.parse_args().verify or [])), allow_nan=False
        )
    )
