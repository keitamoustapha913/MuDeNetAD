"""Verify the baseline, preservation of earlier masks and fallback selection."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize

METHODS = ("prior", "broad", "fine", "either")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    if run["limits"].keys() != {"broad", "fine"} or not all(
        0 <= v <= 1 for v in run["limits"].values()
    ):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]["core"]
        if masks.keys() != set(METHODS) or masks["prior"] != ref:
            raise ValueError(f"Different texture baseline at {key}")
        for method, counts in masks.items():
            t, h, p = counts
            if t != ref[0] or not 0 <= h <= min(t, p):
                raise ValueError(f"Invalid counts at {key}/{method}")
            if ref[2] and counts != ref:
                raise ValueError(f"Overwrote previous detection at {key}")
        if masks["either"] != masks["broad" if masks["broad"][2] else "fine"]:
            raise ValueError(f"Incorrect fallback at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, prior):
    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different product set")
    reports = {}
    for name, pairs in runs.items():
        if pairs.keys() != prior[name].keys():
            raise ValueError("Different seed set")
        reports[name] = {s: audit(run, prior[name][s]) for s, run in pairs.items()}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("normal_parts_texture_outline_results.json"),
    )
    args = parser.parse_args()
    prior = json.loads(args.baseline.read_text())
    for name, pairs in verify(json.loads(args.archive.read_text()), prior).items():
        for seed, report in pairs.items():
            for method, metrics in report.items():
                print(name, seed, method, metrics)
