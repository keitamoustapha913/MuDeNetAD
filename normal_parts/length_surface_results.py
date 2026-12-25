"""Audit whether the surface evidence justifies every changed prediction."""

import argparse
import json
from math import isfinite
from pathlib import Path

from .logical_scan_results import summarize

METHODS = ("prior", "unfiltered", "mean", "quartile")


def valid(scores):
    return scores.keys() == {"finish", "mean", "quartile"} and all(
        isfinite(x) and x >= 0 for x in scores.values()
    )


def audit(run, baseline, scan):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys() or rows.keys() != scan.keys():
        raise ValueError("Different image set")
    limits = run["limits"]
    evidence = run["evidence"]
    if not valid(limits) or not evidence.keys() <= rows.keys():
        raise ValueError("Invalid limits or evidence keys")
    for key, masks in rows.items():
        ref = initial[key]["either"]
        if masks.keys() != set(METHODS) or masks["prior"] != ref:
            raise ValueError(f"Different previous scan at {key}")
        if key not in evidence:
            if any(row != ref for row in masks.values()):
                raise ValueError(f"Unsupported change at {key}")
            continue
        scores = evidence[key]
        old = scan[key]
        if (
            not valid(scores)
            or scores["finish"] <= limits["finish"]
            or old["extended"][1]
            or old["ranked"] != old["length"]
            or old["length"] != ref[1:]
            or not ref[2]
        ):
            raise ValueError(f"Invalid surface conflict at {key}")
        t, h, p = masks["unfiltered"]
        if t != ref[0] or p <= 0 or not 0 <= h <= min(t, p):
            raise ValueError(f"Invalid surface counts at {key}")
        for method in ("mean", "quartile"):
            choice = "unfiltered" if scores[method] > limits[method] else "prior"
            if masks[method] != masks[choice]:
                raise ValueError(f"Incorrect selection at {key}/{method}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = load("compact_completion")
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
