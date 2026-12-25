"""Audit expansion of predicted gaps and changes to spare-part alarms."""

import argparse
import json
from math import isfinite
from pathlib import Path

from .logical_scan_results import summarize

METHODS = ("prior", "selected", "expanded", "resolved")


def audit(run, baseline, scan):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys() or rows.keys() != scan.keys():
        raise ValueError("Different image set")
    if not isfinite(run["limits"]) or run["limits"] < 0:
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]["quartile"]
        if masks.keys() != set(METHODS) or masks["prior"] != ref:
            raise ValueError(f"Different previous scan at {key}")
        for method, counts in masks.items():
            t, h, p = counts
            if t != ref[0] or not 0 <= h <= min(t, p):
                raise ValueError(f"Invalid counts at {key}/{method}")
        _, a, b = masks["selected"]
        _, i, j = masks["expanded"]
        if bool(b) != bool(j) or not 0 <= i - a <= j - b:
            raise ValueError(f"Expansion removed pixels at {key}")
        if masks["resolved"] != masks["expanded"]:
            old = scan[key]
            if (
                old["length"][1]
                or not old["ranked"][1]
                or masks["expanded"] != ref
                or not masks["resolved"][2]
            ):
                raise ValueError(f"Invalid spare replacement at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = load("length_surface")
    scan = load("mobile_scan")
    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different products")
    reports = {}
    for name, pairs in runs.items():
        if pairs.keys() != prior[name].keys():
            raise ValueError("Different seeds")
        reports[name] = {
            s: audit(run, prior[name][s], scan[name][s]["images"])
            for s, run in pairs.items()
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    for name, pairs in verify(json.loads(args.archive.read_text()), args.root).items():
        for seed, report in pairs.items():
            for method, metrics in report.items():
                print(name, seed, method, metrics)
