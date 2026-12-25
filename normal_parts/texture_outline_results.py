"""Verify that outline refinement never adds an alarm or replaces a prior mask."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .texture_residual_results import verify as verify_texture

METHODS = ("neural", "registered", "closed", "core")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if rows.keys() != initial.keys() or run["limits"] != baseline["limits"]:
        raise ValueError("Different image set or calibration")
    for key, masks in rows.items():
        prev = initial[key]
        ref = prev["neural_fallback"]
        if masks.keys() != set(METHODS) or masks["neural"] != ref:
            raise ValueError(f"Different neural prediction or methods at {key}")
        for method, counts in masks.items():
            t, h, p = counts
            if t != ref[0] or not 0 <= h <= min(t, p) or bool(p) != bool(ref[2]):
                raise ValueError(f"Different alarm or invalid counts at {key}/{method}")
            if prev["prior"][2] and counts != prev["prior"]:
                raise ValueError(f"Overwrote previous detection at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(key):
        return json.loads((root / f"normal_parts_{key}_results.json").read_text())

    prior = load("texture_residual")
    verify_texture(prior, load("scale_match"))
    if runs.keys() != prior.keys():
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
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    for name, pairs in verify(json.loads(args.archive.read_text()), args.root).items():
        for seed, report in pairs.items():
            for method, metrics in report.items():
                print(name, seed, method, metrics)
