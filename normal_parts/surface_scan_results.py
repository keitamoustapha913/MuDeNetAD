"""Check the landmark surface comparison against every prior prediction."""

import argparse
import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize

METHODS = ("prior", "extra", "entire", "mixed", "local")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    centers = np.asarray(run["centers"])
    limits = np.asarray(run["limits"])
    if (
        centers.shape != (2, 2)
        or not np.isfinite(centers).all()
        or np.array_equal(*centers)
        or limits.shape != (2,)
        or not np.isfinite(limits).all()
        or not 0 <= limits[1] <= limits[0]
    ):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]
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
        if masks["extra"] != ref and any(
            masks[m] != masks["extra"] for m in ("entire", "local", "mixed")
        ):
            raise ValueError(f"Inconsistent extra component at {key}")
        if any(masks[m] != ref and not masks[m][2] for m in METHODS):
            raise ValueError(f"Removed prior without a replacement at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = {
        k: v
        for k, v in load("logical_scan").items()
        if all(r["route"] == "linked" for r in v.values())
    }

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
