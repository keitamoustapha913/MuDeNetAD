"""Audit each texture extension against the previous fit and its own control."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize

SOURCES = ("local", "aligned", "neural")
METHODS = ("prior", *SOURCES, *(m + "_fallback" for m in SOURCES))


def audit(run, previous):
    rows = run["images"]
    initial = previous["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    if run["limits"].keys() != set(SOURCES) or any(
        type(v) is not int or v < 0 for v in run["limits"].values()
    ):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        if masks.keys() != set(METHODS) or masks["prior"] != initial[key]["guarded"]:
            raise ValueError(f"Different scale scan or methods at {key}")
        t, h, p = masks["prior"]
        for name in SOURCES:
            u, i, q = masks[name]
            if u != t or not 0 <= i <= min(t, q) or not 0 <= i - h <= q - p:
                raise ValueError(f"Inconsistent added pixels at {key}/{name}")
            if masks[name + "_fallback"] != masks["prior" if p else name]:
                raise ValueError(f"Incorrect fallback at {key}/{name}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, prior):
    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different product set")
    reports = {}
    for name, pairs in runs.items():
        if pairs.keys() != prior[name].keys():
            raise ValueError("Different seeds")
        reports[name] = {s: audit(run, prior[name][s]) for s, run in pairs.items()}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--baseline", type=Path, default=Path("normal_parts_scale_match_results.json")
    )
    args = parser.parse_args()
    prior = json.loads(args.baseline.read_text())
    for name, pairs in verify(json.loads(args.archive.read_text()), prior).items():
        for seed, report in pairs.items():
            for method, metrics in report.items():
                print(name, seed, method, metrics)
