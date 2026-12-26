"""Audit whether learned background should replace a suppressed outline warning."""

import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect
from .region_repair_results import run as previous


def compare(prior, stage, outline, colors):
    inspect(prior, stage)
    inspect(prior, outline)
    inspect(prior, colors)
    bounds = np.asarray([stage["limits"][k] for k in ("train", "val")])
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or bounds.min() < 0:
        raise ValueError("Invalid normal background limits")
    modes = ("all", "confirm", "restore", "trim")
    variants = {
        f"{i}_{w}_{mode}": prior.copy()
        for i in range(3)
        for w in (1, 9, 17)
        for mode in modes
    }
    for key, (t, maps) in stage["images"].items():
        gap = outline["images"][key][1].get("stat_grow9")
        strong = "peak" in colors["images"][key][1]
        for name, (h, p) in maps.items():
            row = [t, h, p]
            variants[name + "_all"][key] = row
            if gap and not strong:
                variants[name + "_confirm"][key] = row
                if prior[key][1:] != gap:
                    variants[name + "_restore"][key] = row
                if prior[key][2] > 2 * p:
                    variants[name + "_trim"][key] = row
    return {"before": prior, **variants}


def run(root):
    base = previous(root, return_rows=True)
    records = read(root / "normal_parts_background_intrusion_results.json.xz")
    outlines = read(root / "normal_parts_masked_outline_results.json.xz")
    colors = read(root / "normal_parts_color_mass_gate_results.json.xz")
    report = {}
    for s, products in base.items():
        for product, (route, prior) in products.items():
            if route != "mobile":
                continue
            if set(records[s]) != {"area", "radius"}:
                raise ValueError("Missing background comparison")
            report[s] = {}
            for method, stage in records[s].items():
                variants = compare(prior, stage, outlines[s][product], colors[product])
                report[s][method] = {k: summarize(rows) for k, rows in variants.items()}
    if not report or records.keys() != report.keys():
        raise ValueError("Missing mobile fits")
    return report


if __name__ == "__main__":
    print(json.dumps(run(Path(".")), allow_nan=False))
