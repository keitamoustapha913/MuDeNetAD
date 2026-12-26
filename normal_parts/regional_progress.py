"""Recount fresh regional predictions and compare early and late intervention."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .abundance_progress import verified_rows
from .anchor_progress import compare
from .anchor_progress import progress as previous
from .data import read as photo
from .fragment_progress import summarize_products
from .logical_scan_results import summarize
from .patch_balance_results import read
from .patch_mass_results import replay
from .repair_audit import change
from .verified_pair_results import validate
from .warning_cache import paths, score, unpack


def recount(dataset, cache):
    result = {}
    for seed in ("42", "7"):
        rows = {}
        with lzma.open(cache / f"{seed}.bin.xz", "rb") as stream:
            for path in paths(dataset):
                group = path.parent.name
                shape = photo(path).shape[:2]
                mask = unpack(stream.read((int(np.prod(shape)) + 7) // 8), shape)
                truth = (
                    load_mask(dataset, group, path, shape)
                    if group != "good"
                    else np.zeros_like(mask)
                )
                rows[group + "/" + path.stem] = score(mask, truth)
            if stream.read(1):
                raise ValueError("Trailing prediction data")
        result[seed] = rows
    return result


def audit(old, live, data):
    if old.keys() != live.keys():
        raise ValueError("Unpaired predictions")
    late = replay(old, data)["mass"]
    changes = {}
    for key, row in live.items():
        validate(row, old[key][0])
        if row != old[key]:
            proposals = data["images"][key][1]
            if proposals["stable"][2] or not proposals["mass"][2]:
                raise ValueError("Changed without new regional evidence")
            changes[key] = [old[key], row]
    return {"changes": changes, "late": summarize(late), "effect": change(old, live)}


def progress(root, live, *, early=False):
    previous(root)
    base, _ = compare(root)
    products, _ = verified_rows(root)
    material = read(root / "normal_parts_density_live.json.xz")
    archive = read(root / "normal_parts_patch_mass.json.xz")
    if live.keys() != base.keys():
        raise ValueError("Missing complete fit")
    details = {}
    for seed, rows in live.items():
        details[seed] = audit(base[seed]["images"], rows, archive[seed])
        products[seed]["breakfast_box"] = material[seed]["images"]
        products[seed]["screw_bag"] = (
            rows if early else replay(base[seed]["images"], archive[seed])["mass"]
        )
    return summarize_products(products) | {"regional": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early", action="store_true")
    parser.add_argument("--verify", nargs=2, type=Path, metavar=("ROOT", "CACHE"))
    args = parser.parse_args()
    saved = read(Path("normal_parts_regional_live.json.xz"))
    if args.verify and recount(*args.verify) != saved:
        raise ValueError("Saved counts differ from packed masks")
    print(json.dumps(progress(Path("."), saved, early=args.early), allow_nan=False))
