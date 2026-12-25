"""Audit fallback damage checks on learned regions."""

import argparse
import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize

CONTROLS = ("prior", "global", "material", "component", "texture", "joined")

METHODS = (*CONTROLS, "supported", "full")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    limits = [*run["limits"], *run["instances"], run["texture"]]
    if not run["limits"] or not np.isfinite(limits).all():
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
        if ref[2] and any(masks[m] != ref for m in CONTROLS):
            raise ValueError(f"Changed prior detection at {key}")
        first = next(
            (masks[m] for m in ("material", "component", "texture") if masks[m][2]), ref
        )
        if masks["joined"] != first:
            raise ValueError(f"Invalid fallback at {key}")
        supported = masks["supported"]
        for small, large in [
            (initial[key]["confirmed"], supported),
            (supported, initial[key]["guarded"]),
        ]:
            if not 0 <= large[1] - small[1] <= large[2] - small[2]:
                raise ValueError(f"Invalid mixing decision at {key}")
        if supported[2] and masks["full"] != supported:
            raise ValueError(f"Overwrote supported prediction at {key}")
        if not ref[2] and masks["full"] != first:
            raise ValueError(f"Inconsistent full fallback at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = load("region_contact")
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
