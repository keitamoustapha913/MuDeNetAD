"""Check regional novelty against the previous instance predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize

METHODS = ("prior", "global", "local", "resolved")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    limits = np.asarray(run["limits"])
    if (
        limits.ndim != 2
        or limits.shape[1] != 3
        or not np.isfinite(limits).all()
        or (limits < 0).any()
        or not limits.any()
    ):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]["joined"]
        if masks.keys() != set(METHODS) or masks["prior"] != ref:
            raise ValueError(f"Different previous scan at {key}")
        for method, counts in masks.items():
            t, h, p = counts
            if (
                not all(type(n) is int for n in counts)
                or t != ref[0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts at {key}/{method}")
        if ref[2] and (masks["global"] != ref or masks["local"] != ref):
            raise ValueError(f"Overwrote previous alarm at {key}")
        if not ref[2] and masks["resolved"] != masks["local"]:
            raise ValueError(f"Inconsistent fallback at {key}")
        if (
            ref[2]
            and masks["resolved"] != ref
            and (not masks["resolved"][2] or masks["resolved"][1] + ref[1] > ref[0])
        ):
            raise ValueError(f"Inconsistent replacement at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = load("region_scale")
    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different products")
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
