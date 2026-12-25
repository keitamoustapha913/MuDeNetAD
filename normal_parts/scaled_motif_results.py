"""Audit smaller motif matches on the integrated surface predictions."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .surface_context_check import expected
from .weak_texture_results import select


def audit(run, base):
    limits = run["limits"]
    if limits.keys() != {"validation", "training"} or not all(
        -1 <= v <= 1 for v in limits.values()
    ):
        raise ValueError("Invalid normal correlation limits")
    rows = run["images"]
    if rows.keys() != base.keys():
        raise ValueError("Different image set")
    for key, masks in rows.items():
        if masks.keys() != {"validation", "both"}:
            raise ValueError("Missing controls")
        for counts in masks.values():
            t, h, p = counts
            if (
                not all(type(v) is int for v in counts)
                or t != base[key][0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts for {key}")
        if (masks["both"][2] or limits["training"] <= limits["validation"]) and masks[
            "validation"
        ] != masks["both"]:
            raise ValueError("Inconsistent calibration")
    report = {"prior": summarize(base)}
    for name in ("validation", "both"):
        for fallback in (True, False):
            label = name + ("_fallback" if fallback else "_priority")
            report[label] = summarize(select(rows, base, (name,), fallback))
    return report


def verify(runs, root):
    prior = expected(root)
    mobile = json.loads((root / "normal_parts_weak_texture_results.json").read_text())
    if not runs or runs.keys() != mobile.keys():
        raise ValueError("Different products")
    result = {}
    for product, pairs in runs.items():
        if pairs.keys() != prior[product].keys():
            raise ValueError("Different seeds")
        result[product] = {
            seed: audit(run, prior[product][seed]) for seed, run in pairs.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
