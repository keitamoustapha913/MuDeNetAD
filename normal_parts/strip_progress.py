"""Audit local damage predictions on valid pairs and all retained earlier masks."""

import argparse
import json
from math import isfinite
from pathlib import Path

from .abundance_progress import verified_rows
from .fragment_progress import summarize_products
from .motif_progress import choices, incoming, read
from .motif_progress import progress as previous
from .repair_audit import change
from .strip_control import summarize_control
from .substance_results import combine, summarize
from .warning_cache import verified_masks


def replay(old, keys, data):
    if data["images"].keys() != keys or not keys <= old.keys():
        raise ValueError("Different aligned pairs")
    limits = data["limits"]
    if set(limits) != {"train", "val"} or any(
        set(v) != {"mass", "peak"}
        or not all(isfinite(x) and x >= 0 for x in v.values())
        for v in limits.values()
    ):
        raise ValueError("Invalid normal calibration")
    variants = {
        f"{kind}_{group}": old.copy()
        for kind in ("peak", "mass")
        for group in ("train", "val", "both")
    }
    for k, response in data["images"].items():
        if set(response) != {"mass", "peak"}:
            raise ValueError("Missing signal")
        for kind, (value, mask, shared) in response.items():
            combine(old[k], mask, shared)
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid score")
            if old[k][2]:
                continue
            thresholds = {group: v[kind] for group, v in limits.items()}
            thresholds["both"] = max(thresholds.values())
            for group, threshold in thresholds.items():
                if value > threshold:
                    variants[f"{kind}_{group}"][k] = mask
    return variants


def comparison(root):
    records = read(root / "normal_parts_strip_practice.json.xz")
    earlier = read(root / "normal_parts_motif_gap.json.xz")
    base = incoming(root)
    if records.keys() != base.keys():
        raise ValueError("Missing paired inspector")
    results = {}
    chosen = {}
    for s, record in records.items():
        old = choices(base[s], earlier[s])[0]
        if set(record["practice"]) != {s, "13", "31"}:
            raise ValueError("Missing training control")
        results[s] = {"control": summarize_control(record["control"])}
        for start, data in record["practice"].items():
            modes = replay(old, record["density"]["peaks"].keys(), data)
            results[s][start] = {
                name: {
                    "summary": summarize(rows),
                    "changes": {k: r for k, r in rows.items() if old[k] != r},
                }
                for name, rows in modes.items()
            }
            if start == s:
                chosen[s] = modes["mass_both"]
                results[s]["effect"] = change(old, chosen[s])
    return chosen, results


def progress(root, dataset=None, cache=None):
    previous(root)
    products, _ = verified_rows(root)
    material = read(root / "normal_parts_density_live.json.xz")
    chosen, results = comparison(root)
    for s, rows in chosen.items():
        if dataset is not None:
            for _ in verified_masks(dataset, cache, s, {"images": rows}):
                pass
        products[s]["breakfast_box"] = material[s]["images"]
        products[s]["screw_bag"] = rows
    return summarize_products(products) | {
        "strip": results,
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
