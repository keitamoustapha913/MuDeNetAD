"""Audit support, overlap and cross-start transfer for missing attachments."""

import argparse
import json
from math import isfinite
from pathlib import Path

from .abundance_progress import verified_rows
from .anchor_review import accept
from .axis_review_progress import progress as previous
from .fragment_progress import summarize_products
from .logical_scan_results import summarize
from .patch_balance_results import read
from .protected_results import records
from .repair_audit import change
from .verified_pair_results import validate
from .warning_cache import verified_masks


def replay(old, cached, data, seed):
    overlaps = data["overlaps"][seed]
    if (
        data["images"].keys() != overlaps.keys()
        or not isfinite(data["limit"])
        or data["limit"] < data["low"]
    ):
        raise ValueError("Invalid normal limits or missing intersections")
    modes = {name: old.copy() for name in ("replace", "silent", "disjoint", "guarded")}
    for k, (area, confidence, t, masks) in data["images"].items():
        if not isfinite(confidence) or not isfinite(area) or area <= data["low"]:
            raise ValueError("Invalid candidate")
        row = [t, *masks["hull"]]
        validate(row, old[k][0])
        if area <= data["limit"]:
            continue
        if old[k] != cached[k]:
            raise ValueError("Earlier correction invalidates cached overlap")
        _, h, p = old[k]
        _, a, b = row
        shared = overlaps[k]
        if not max(0, h + a - t) <= shared <= min(h, a) + min(p - h, b - a):
            raise ValueError("Impossible overlap")
        modes["replace"][k] = row
        if not p:
            modes["silent"][k] = row
        if not shared:
            modes["disjoint"][k] = row
        if accept(area, data["limit"], p, b, shared):
            modes["guarded"][k] = row
    return modes


def compare(root):
    first = read(root / "normal_parts_visible_anchor.json.xz")
    checks = read(root / "normal_parts_visible_overlap.json.xz")
    cached = records(root)
    base = read(root / "normal_parts_axis_review_live.json.xz")
    if (
        set(checks) != {"42", "7", "13", "31"}
        or not first.keys() == cached.keys() == base.keys()
    ):
        raise ValueError("Missing comparisons")
    for s, record in first.items():
        if record != {k: checks[s][k] for k in ("limit", "low", "high", "images")}:
            raise ValueError("Candidate refit changed")
    results = {}
    selected = {}
    for seed, record in base.items():
        old = record["images"]
        results[seed] = {}
        for start, data in checks.items():
            modes = replay(old, cached[seed]["images"], data, seed)
            if start == seed:
                selected[seed] = {"route": "mobile", "images": modes["guarded"]}
            results[seed][start] = {
                m: {
                    "metrics": summarize(rows),
                    "changes": {k: r for k, r in rows.items() if old[k] != r},
                }
                for m, rows in modes.items()
            }
    return selected, results


def progress(root, dataset=None, cache=None):
    previous(root)
    products, _ = verified_rows(root)
    selected, checks = compare(root)
    base = read(root / "normal_parts_axis_review_live.json.xz")
    material = read(root / "normal_parts_density_live.json.xz")
    for seed, record in selected.items():
        if dataset is not None:
            for _ in verified_masks(dataset, cache, seed, record):
                pass
        checks[seed]["effect"] = change(base[seed]["images"], record["images"])
        products[seed]["breakfast_box"] = material[seed]["images"]
        products[seed]["screw_bag"] = record["images"]
    return summarize_products(products) | {
        "anchor": checks,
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
