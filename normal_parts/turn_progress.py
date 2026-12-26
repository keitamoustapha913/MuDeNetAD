"""Verify the bounded symmetry extension and measure paired changes."""

import argparse
import json
from pathlib import Path

from .abundance_progress import verified_rows
from .data import load_normals
from .fragment_progress import summarize_products
from .patch_balance_results import read
from .regional_progress import progress as previous
from .repair_audit import change
from .substance_results import baseline, evaluate
from .turn_support import eligible, pair_limit
from .warning_cache import verified_masks


def extend(old, data, name="9_0_31"):
    limit = data["pair_limit"]
    if type(limit) is not int or limit < 0:
        raise ValueError("Invalid pair area")
    expanded = evaluate(old, data)[name]["grow"]
    rows = old.copy()
    for key, prior in old.items():
        _, proposal, intersection = data["images"][key][name]
        if eligible(prior[2], proposal[2], intersection[2], limit):
            rows[key] = expanded[key]
    return rows


def progress(root, dataset=None, cache=None):
    previous(root, read(root / "normal_parts_regional_live.json.xz"))
    products, _ = verified_rows(root)
    material = read(root / "normal_parts_density_live.json.xz")
    records = read(root / "normal_parts_turn_support.json.xz")
    base = baseline(root)
    if base.keys() != records.keys():
        raise ValueError("Missing complete fit")
    if dataset is not None:
        limit = pair_limit(load_normals(dataset / "train/good"))
        if any(data["pair_limit"] != limit for data in records.values()):
            raise ValueError("Unexpected calibration")
    effects = {}
    for s, old in base.items():
        rows = extend(old, records[s])
        if dataset is not None:
            for _ in verified_masks(dataset, cache, s, {"images": rows}):
                pass
        effects[s] = {
            "change": change(old, rows),
            "images": {k: [old[k], v] for k, v in rows.items() if old[k] != v},
        }
        products[s]["breakfast_box"] = material[s]["images"]
        products[s]["screw_bag"] = rows
    return summarize_products(products) | {
        "turn": effects,
        "verified": dataset is not None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", nargs=2, type=Path, metavar=("ROOT", "CACHE"))
    print(
        json.dumps(
            progress(Path("."), *(parser.parse_args().verify or [])), allow_nan=False
        )
    )
